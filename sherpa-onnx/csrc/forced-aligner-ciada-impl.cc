// sherpa-onnx/csrc/forced-aligner-ciada-impl.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/forced-aligner-ciada-impl.h"

#include <algorithm>
#include <cmath>
#include <future>  // NOLINT
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if __ANDROID_API__ >= 9
#include "android/asset_manager.h"
#include "android/asset_manager_jni.h"
#endif

#if __OHOS__
#include "rawfile/raw_file_manager.h"
#endif

#include "sherpa-onnx/csrc/fa-ciada-features.h"
#include "sherpa-onnx/csrc/fa-ciada-search.h"
#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"

namespace sherpa_onnx {

// Columns of the output of the speech model before it are not phones
static constexpr int32_t kFirstPhone = 4;

static const ForcedAlignerConfig &Check(const ForcedAlignerConfig &config) {
  if (config.model_dir.empty()) {
    throw std::invalid_argument("ForcedAligner: model_dir must not be empty");
  }
  if (config.lexicon.empty()) {
    throw std::invalid_argument("ForcedAligner: lexicon must not be empty");
  }
  return config;
}

ForcedAlignerCiadaImpl::ForcedAlignerCiadaImpl(
    const ForcedAlignerConfig &config)
    : config_(Check(config)),
      model_(config),
      lexicon_(FaLexicon::Load(config.lexicon)) {}

template <typename Manager>
ForcedAlignerCiadaImpl::ForcedAlignerCiadaImpl(
    Manager *mgr, const ForcedAlignerConfig &config)
    : config_(Check(config)), model_(mgr, config) {
  auto buf = ReadFile(mgr, config.lexicon);
  lexicon_ = FaLexicon::LoadFromString(std::string(buf.begin(), buf.end()));
}

#if __ANDROID_API__ >= 9
template ForcedAlignerCiadaImpl::ForcedAlignerCiadaImpl(
    AAssetManager *mgr, const ForcedAlignerConfig &config);
#endif

#if __OHOS__
template ForcedAlignerCiadaImpl::ForcedAlignerCiadaImpl(
    NativeResourceManager *mgr, const ForcedAlignerConfig &config);
#endif

std::unique_ptr<OfflineStream> ForcedAlignerCiadaImpl::CreateStream() const {
  // This stream keeps the samples
  SpeakerDiarizationTag tag;
  tag.sample_rate = kCiadaSampleRate;
  return std::make_unique<OfflineStream>(tag);
}

// Text that is already split into words stays as it is, also if it is Chinese
// or Japanese. It is split if a smaller share of its words is unknown that way
// than if it is cut into characters.
static std::vector<std::string> Tokenize(const std::string &text,
                                         const FaLexicon &lexicon) {
  std::vector<std::string> words = TokenizeFaTextOnWhitespace(text);
  std::vector<std::string> others = TokenizeFaText(text, lexicon);
  auto count_unknown = [&lexicon](const std::vector<std::string> &v) {
    return std::count_if(v.begin(), v.end(), [&lexicon](const auto &w) {
      return lexicon.Get(w).empty();
    });
  };
  int64_t num_unknown = count_unknown(words);
  int64_t num_others_unknown = count_unknown(others);
  bool is_split = num_unknown * static_cast<int64_t>(others.size()) <
                  num_others_unknown * static_cast<int64_t>(words.size());
  return num_unknown == 0 || is_split ? words : others;
}

// Throws if a step needs more memory than we want to use.
static void CheckSize(double num_bytes) {
  constexpr double kMaxBytes = 2e9;
  if (num_bytes > kMaxBytes) {
    throw std::runtime_error(
        "ForcedAligner: the recording or its text is too long, or the text "
        "does not match the recording. Please cut a long recording at a pause "
        "and align the parts one by one");
  }
}

static int32_t ArgMax(const FaCiadaSpeech &speech, int32_t row,
                      int32_t vocab_size) {
  const float *p =
      speech.log_probs.data() + static_cast<size_t>(row) * vocab_size;
  return static_cast<int32_t>(std::max_element(p, p + vocab_size) - p);
}

// Many seconds of silence at the ends make the words less exact.
//
// In a hiss the speech model sometimes imagines a phone. A phone counts as
// speech only if the model is sure of it, or it is louder than the quiet parts
// of the recording, or there are others close to it.
//
// @param mel It is returned by ComputeCiadaMel()
//
// @return Return the samples [begin, end) to use. It is the whole recording
//         unless there are at least 4 s of silence at its ends.
static std::pair<int32_t, int32_t> TrimSilence(const FaCiadaSpeech &speech,
                                               const std::vector<float> &mel,
                                               int32_t num_samples,
                                               int32_t vocab_size) {
  constexpr int32_t kKeepRows = 50;  // 1 s
  constexpr int32_t kNearRows = 25;  // 0.5 s
  const float kSure = std::log(0.5f);
  constexpr float kLouder = 1;  // natural log

  std::vector<int32_t> rows;    // in which a phone is heard
  std::vector<int32_t> begins;  // the first row of each phone
  std::vector<bool> is_sure;
  int32_t previous = -1;
  for (int32_t r = 0; r != speech.num_rows; ++r) {
    int32_t unit = ArgMax(speech, r, vocab_size);
    if (unit >= kFirstPhone) {
      rows.push_back(r);
      is_sure.push_back(
          speech.log_probs[static_cast<size_t>(r) * vocab_size + unit] >=
          kSure);
      if (unit != previous) {
        begins.push_back(r);
      }
    }
    previous = unit;
  }
  auto num_steps = static_cast<int32_t>(mel.size() / kCiadaMelDim);
  if (rows.empty() || num_steps == 0) {
    return {0, num_samples};
  }

  std::vector<float> loudness(num_steps);
  for (int32_t t = 0; t != num_steps; ++t) {
    auto p = mel.begin() + static_cast<size_t>(t) * kCiadaMelDim;
    loudness[t] = std::accumulate(p, p + kCiadaMelDim, 0.0f) / kCiadaMelDim;
  }
  std::vector<float> sorted = loudness;
  auto quiet = sorted.begin() + (num_steps - 1) / 5;
  std::nth_element(sorted.begin(), quiet, sorted.end());
  float loud = *quiet + kLouder;

  auto is_speech = [&](size_t i) {
    int32_t r = rows[i];
    if (is_sure[i]) {
      return true;
    }
    // The row is about the 65 ms after its start
    for (int32_t k = 1; k != 14; ++k) {
      int32_t t = std::min(r * kCiadaStepsPerRow + k, num_steps - 1);
      if (loudness[t] >= loud) {
        return true;
      }
    }
    return std::upper_bound(begins.begin(), begins.end(), r + kNearRows) -
               std::lower_bound(begins.begin(), begins.end(), r - kNearRows) >=
           3;
  };
  size_t first = 0;
  while (first != rows.size() && !is_speech(first)) {
    ++first;
  }
  size_t last = rows.size() - 1;
  if (first == rows.size()) {
    first = 0;
  } else {
    while (!is_speech(last)) {
      --last;
    }
  }

  int32_t begin = std::max(0, rows[first] - kKeepRows) * kCiadaRowSamples;
  int32_t end =
      std::min(num_samples, (rows[last] + kKeepRows + 2) * kCiadaRowSamples);
  if (num_samples - (end - begin) < 4 * kCiadaSampleRate) {
    return {0, num_samples};
  }
  return {begin, end};
}

std::vector<std::string> ForcedAlignerCiadaImpl::GetHeardPhones(
    const FaCiadaSpeech &speech, int32_t begin, int32_t end) const {
  std::vector<std::string> ans;
  int32_t previous = 0;
  for (int32_t r = begin; r != end; ++r) {
    int32_t unit = ArgMax(speech, r, model_.VocabSize());
    if (unit != previous && model_.IsPhone(unit)) {
      ans.push_back(model_.GetPhone(unit));
    }
    previous = unit;
  }
  if (ans.empty()) {
    ans.push_back("ə");
  }
  return ans;
}

std::vector<std::vector<std::string>> ForcedAlignerCiadaImpl::GetPhones(
    const std::vector<std::string> &words, const FaCiadaSpeech &speech) const {
  // pronunciations[i][j] contains the phones of the j-th pronunciation of the
  // i-th word, and units[i][j] what the speech model calls them.
  auto pronunciations = ResolveFaPronunciations(words, lexicon_);
  std::vector<std::vector<std::vector<int32_t>>> units(words.size());
  bool need_choice = false;
  int32_t num_oov = 0;
  for (size_t i = 0; i != words.size(); ++i) {
    std::vector<std::vector<std::string>> valid;
    for (auto &phones : pronunciations[i]) {
      std::vector<int32_t> u;
      for (const auto &phone : phones) {
        auto v = model_.GetUnits(phone);
        u.insert(u.end(), v.begin(), v.end());
      }
      if (u.empty()) {
        SHERPA_ONNX_LOGE("No IPA symbol in the phones of '%s'. Ignore them",
                         words[i].c_str());
        continue;
      }
      units[i].push_back(std::move(u));
      valid.push_back(std::move(phones));
    }
    pronunciations[i] = std::move(valid);
    num_oov += pronunciations[i].empty();
    need_choice = need_choice || pronunciations[i].size() != 1;
  }

  if (num_oov > 0) {
    SHERPA_ONNX_LOGE(
        "%d of %d words are out-of-vocabulary. We use the phones that the "
        "model hears in their place",
        num_oov, static_cast<int32_t>(words.size()));
  }

  std::vector<FaCiadaChoice> choices;
  if (need_choice) {
    choices =
        ChooseCiadaPronunciations(speech.log_probs.data(), speech.num_rows,
                                  model_.VocabSize(), units, kFirstPhone);
    if (choices.empty()) {
      return {};
    }
  }

  std::vector<std::vector<std::string>> ans(words.size());
  for (size_t i = 0; i != words.size(); ++i) {
    if (pronunciations[i].empty()) {
      ans[i] = GetHeardPhones(speech, choices[i].begin_row, choices[i].end_row);
    } else {
      int32_t k = need_choice ? choices[i].pronunciation : 0;
      ans[i] = std::move(pronunciations[i][k]);
    }
  }
  return ans;
}

std::vector<FaCiadaChoice> ForcedAlignerCiadaImpl::FindPhones(
    const std::vector<std::string> &phones, const FaCiadaSpeech &speech) const {
  std::vector<std::vector<std::vector<int32_t>>> units(phones.size());
  for (size_t k = 0; k != phones.size(); ++k) {
    // A phone without units matches anything
    std::vector<int32_t> u = model_.GetUnits(phones[k]);
    if (!u.empty()) {
      units[k].push_back(std::move(u));
    }
  }
  return ChooseCiadaPronunciations(speech.log_probs.data(), speech.num_rows,
                                   model_.VocabSize(), units, kFirstPhone);
}

// Makes a tier in which the intervals tile the whole recording. gap is the
// label of the time between two intervals.
static AlignmentTier MakeTier(const std::string &name,
                              const std::vector<AlignmentInterval> &intervals,
                              float duration, const std::string &gap) {
  AlignmentTier tier;
  tier.name = name;
  float t = 0;
  for (const auto &interval : intervals) {
    if (interval.start > t) {
      tier.intervals.push_back({t, interval.start, gap});
    }
    tier.intervals.push_back(interval);
    t = interval.end;
  }
  if (duration > t) {
    tier.intervals.push_back({t, duration, gap});
  }
  return tier;
}

ForcedAlignmentResult ForcedAlignerCiadaImpl::Compute(
    const OfflineStream *stream, const std::string &text) const {
  if (!stream) {
    SHERPA_ONNX_LOGE("ForcedAligner: null stream; returning an empty result");
    return {};
  }
  std::vector<std::string> words = Tokenize(text, lexicon_);
  if (words.empty()) {
    SHERPA_ONNX_LOGE("ForcedAligner: empty text; returning an empty result");
    return {};
  }
  std::vector<float> samples = stream->GetFrames();
  auto num_samples = static_cast<int32_t>(samples.size());
  if (num_samples < kCiadaSampleRate / 10) {
    SHERPA_ONNX_LOGE(
        "ForcedAligner: the recording is shorter than 0.1 s; returning an "
        "empty result");
    return {};
  }
  auto range = std::minmax_element(samples.begin(), samples.end());
  if (*range.first == *range.second) {
    SHERPA_ONNX_LOGE(
        "ForcedAligner: the recording is silent; returning an empty result");
    return {};
  }
  bool debug = stream->GetOptionInt("debug", config_.debug);

  PrepareCiadaSamples(&samples);
  // The bands do not depend on the speech model, so they are computed beside it
  std::future<std::vector<float>> bands = std::async(
      config_.num_threads > 1 ? std::launch::async : std::launch::deferred,
      ComputeCiadaMel, samples.data(), num_samples);
  int32_t vocab_size = model_.VocabSize();
  FaCiadaSpeech speech = model_.RunSpeech(samples.data(), num_samples);
  std::vector<float> mel = bands.get();
  auto [begin, end] = TrimSilence(speech, mel, num_samples, vocab_size);
  if (end - begin != num_samples) {
    // In loud noise the speech model may hear only a few phones. What is left
    // must have room for the text: read speech has 8 to 15 phones a second.
    constexpr int32_t kFastPhonesPerSecond = 20;
    size_t num_phones = 0;
    for (const auto &phones : GetPhones(words, speech)) {
      num_phones += phones.size();
    }
    if (num_phones * kCiadaSampleRate >
        static_cast<size_t>(end - begin) * kFastPhonesPerSecond) {
      begin = 0;
      end = num_samples;
    }
  }
  // The memory of the networks grows with the length
  constexpr int32_t kMaxSamples = 12 * 60 * kCiadaSampleRate;
  if (end - begin > kMaxSamples) {
    throw std::runtime_error(
        "ForcedAligner: the recording is longer than 12 minutes. Please cut it "
        "at a pause and align the parts one by one");
  }
  if (end - begin != num_samples) {
    speech = model_.RunSpeech(samples.data() + begin, end - begin);
    mel = ComputeCiadaMel(samples.data() + begin, end - begin);
  }

  std::vector<std::vector<std::string>> phones = GetPhones(words, speech);
  std::vector<std::string> all_phones;
  std::vector<int32_t> word_ids;
  std::vector<FaCiadaPhoneLength> lengths;
  for (size_t i = 0; i != phones.size(); ++i) {
    for (const auto &phone : phones[i]) {
      all_phones.push_back(phone);
      word_ids.push_back(static_cast<int32_t>(i));
      lengths.push_back(model_.GetLength(phone));
    }
  }
  if (debug) {
    SHERPA_ONNX_LOGE("debug: words: %d, phones: %d, rows: %d",
                     static_cast<int32_t>(words.size()),
                     static_cast<int32_t>(all_phones.size()), speech.num_rows);
  }

  // It is twice as fast as the fastest speech
  constexpr int32_t kMaxPhonesPerSecond = 50;
  // In a recording that is longer than 15 s, we look for each phone only up to
  // 5 s away from where the speech model has it. If that turns out to be too
  // narrow, we look again in a wider range.
  constexpr int32_t kLongSteps = 15 * kCiadaSampleRate / kCiadaStepSamples;
  constexpr int32_t kMargin = 5 * kCiadaSampleRate / kCiadaStepSamples;
  FaCiadaPath path;
  bool ok = !phones.empty() &&
            all_phones.size() * kCiadaSampleRate <=
                static_cast<size_t>(end - begin) * kMaxPhonesPerSecond;
  if (ok) {
    NormalizeCiadaMel(speech.log_probs.data(), speech.num_rows, vocab_size,
                      &mel);
    auto num_steps = static_cast<int32_t>(mel.size() / kCiadaMelDim);
    std::vector<FaCiadaChoice> places;
    if (num_steps > kLongSteps) {
      places = FindPhones(all_phones, speech);
    }
    auto num_phones = static_cast<int32_t>(all_phones.size());
    size_t full_size = MakeFullCiadaBand(num_phones, num_steps).offset.back();
    for (int32_t margin = kMargin;; margin *= 4) {
      FaCiadaBand band = places.empty()
                             ? MakeFullCiadaBand(num_phones, num_steps)
                             : MakeCiadaBand(places, num_steps, margin);
      // The scores of a phone at a step take 24 bytes, and each of the two
      // searches takes another 8 for the phone and for the pause before it
      CheckSize(40.0 * band.offset.back());
      ok = SearchCiadaPath(
          model_.RunScores(mel, speech, all_phones, word_ids, band), word_ids,
          lengths, &path, config_.num_threads);
      if (band.offset.back() == full_size ||
          (ok && IsInsideBand(path, band, num_steps))) {
        break;
      }
    }
  }
  if (!ok) {
    throw std::runtime_error(
        "ForcedAligner: alignment failed. The recording is too short for the "
        "text");
  }

  float duration = static_cast<float>(num_samples) / kCiadaSampleRate;
  float offset = static_cast<float>(begin) / kCiadaSampleRate;
  float limit = static_cast<float>(end - begin) / kCiadaSampleRate;
  auto num_phones = static_cast<int32_t>(all_phones.size());
  std::vector<AlignmentInterval> phone_intervals(num_phones);
  // Every phone gets some time, also if the recording is not of this text. A
  // TextGrid must not contain empty intervals.
  constexpr float kMinSeconds = 0.001f;
  float t = 0;  // earliest start of the phone
  for (int32_t k = 0; k != num_phones; ++k) {
    float latest = limit - (num_phones - k) * kMinSeconds;
    t = std::max(t, std::min(path.start[k] * kCiadaStepSeconds, latest));
    phone_intervals[k].start = t;
    t += kMinSeconds;
    phone_intervals[k].end = std::min(path.end[k] * kCiadaStepSeconds, limit);
    phone_intervals[k].text = std::move(all_phones[k]);
  }
  for (int32_t k = 0; k != num_phones; ++k) {
    auto &p = phone_intervals[k];
    if (k + 1 != num_phones) {
      p.end = std::min(p.end, phone_intervals[k + 1].start);
    }
    p.end = std::max(p.end, p.start + kMinSeconds) + offset;
  }
  for (auto &p : phone_intervals) {
    p.start += offset;
  }

  // Speech that is cut off at an end of the recording begins or ends there
  constexpr float kAtEdge = 0.03f;
  if (phone_intervals.front().start <= kAtEdge) {
    phone_intervals.front().start = 0;
  }
  if (phone_intervals.back().end >= duration - kAtEdge) {
    phone_intervals.back().end = duration;
  }

  // Two words without a pause between them share an edge. The two sides of it
  // are placed separately, so they may be a fraction of a step apart.
  for (int32_t k = 0; k + 1 != num_phones; ++k) {
    float start = phone_intervals[k + 1].start;
    if (start - phone_intervals[k].end < kCiadaStepSeconds) {
      phone_intervals[k].end = start;
    }
  }

  std::vector<AlignmentInterval> word_intervals(words.size());
  for (int32_t k = 0; k != num_phones; ++k) {
    auto &w = word_intervals[word_ids[k]];
    if (w.text.empty()) {
      w.start = phone_intervals[k].start;
      w.text = std::move(words[word_ids[k]]);
    }
    w.end = phone_intervals[k].end;
  }

  ForcedAlignmentResult ans;
  ans.duration = duration;
  ans.tiers.push_back(MakeTier("phones", phone_intervals, duration, "sil"));
  ans.tiers.push_back(MakeTier("words", word_intervals, duration, ""));
  return ans;
}

}  // namespace sherpa_onnx
