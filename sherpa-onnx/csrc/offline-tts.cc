// sherpa-onnx/csrc/offline-tts.cc
//
// Copyright (c)  2023  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-tts.h"

#include <cmath>
#include <map>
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

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/offline-tts-impl.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

namespace {

struct SilenceInterval {
  int32_t start;
  int32_t end;
};

}  // namespace

// Supported range for --tts-silence-scale. The lower bound keeps a pause from
// collapsing to nothing; the upper bound is a sanity limit, far below the
// value at which interval_length * scale would overflow an int32_t.
static constexpr float kMinSilenceScale = 0.01f;
static constexpr float kMaxSilenceScale = 10.0f;

GeneratedAudio GeneratedAudio::ScaleSilence(float scale) const {
  if (scale == 1) {
    return *this;
  }

  // scale is normally within (0, 1), since it is used to shorten long pauses,
  // but scaling a pause up is also useful. Values outside the supported range
  // are rejected: n below is computed as interval_length * scale and converted
  // to an int32_t, and NaN, infinity or a very large scale make that
  // conversion undefined. Note that any comparison with NaN is false, so NaN
  // is rejected here as well.
  if (!(scale >= kMinSilenceScale && scale <= kMaxSilenceScale)) {
    SHERPA_ONNX_LOGE("Silence scale %f is not in [%.2f, %.2f]. Skip scaling.",
                     scale, kMinSilenceScale, kMaxSilenceScale);
    return *this;
  }
  // if the interval is larger than 0.2 second, then we assume it is a pause
  int32_t threshold = static_cast<int32_t>(sample_rate * 0.2);

  std::vector<SilenceInterval> intervals;
  int32_t num_samples = static_cast<int32_t>(samples.size());

  int32_t last = -1;
  int32_t i = 0;
  for (i = 0; i != num_samples; ++i) {
    if (fabs(samples[i]) <= 0.01) {
      if (last == -1) {
        last = i;
      }
      continue;
    }

    if (last != -1 && i - last < threshold) {
      last = -1;
      continue;
    }

    if (last != -1) {
      intervals.push_back({last, i});
      last = -1;
    }
  }

  if (last != -1 && num_samples - last > threshold) {
    intervals.push_back({last, num_samples});
  }

  if (intervals.empty()) {
    return *this;
  }

  GeneratedAudio ans;
  ans.sample_rate = sample_rate;
  ans.samples.reserve(samples.size());

  i = 0;
  for (const auto &interval : intervals) {
    ans.samples.insert(ans.samples.end(), samples.begin() + i,
                       samples.begin() + interval.start);
    i = interval.end;
    int32_t len = interval.end - interval.start;
    int32_t n = static_cast<int32_t>(len * scale);

    if (n <= len) {
      ans.samples.insert(ans.samples.end(), samples.begin() + interval.start,
                         samples.begin() + interval.start + n);
    } else {
      // scale > 1: copying n samples from interval.start would run past the
      // end of the pause into the following speech (audible as a repeated
      // word onset) and can read out of bounds on the final interval.
      // Copy the pause once, then extend it with silence.
      ans.samples.insert(ans.samples.end(), samples.begin() + interval.start,
                         samples.begin() + interval.end);
      ans.samples.insert(ans.samples.end(), n - len, 0.0f);
    }
  }

  if (i < num_samples) {
    ans.samples.insert(ans.samples.end(), samples.begin() + i, samples.end());
  }

  return ans;
}

std::string GenerationConfig::GetExtraString(
    const std::string &key, const std::string &def /*= ""*/) const {
  auto it = extra.find(key);
  return it == extra.end() ? def : it->second;
}

int32_t GenerationConfig::GetExtraInt(const std::string &key,
                                      int32_t def) const {
  auto it = extra.find(key);
  if (it == extra.end()) {
    return def;
  }

  return ToIntOrDefault(it->second, def);
}

float GenerationConfig::GetExtraFloat(const std::string &key, float def) const {
  auto it = extra.find(key);
  if (it == extra.end()) {
    return def;
  }

  return ToFloatOrDefault(it->second, def);
}

std::string GenerationConfig::ToString() const {
  std::ostringstream os;

  os << "GenerationConfig(";
  os << "silence_scale=" << silence_scale;
  os << ", speed=" << speed;
  os << ", sid=" << sid;
  os << ", num_steps=" << num_steps;
  os << ", reference_audio_len=" << reference_audio.size();
  os << ", reference_sample_rate=" << reference_sample_rate;

  if (!reference_text.empty()) {
    os << ", reference_text=\"" << reference_text << "\"";
  }

  if (!extra.empty()) {
    os << ", extra={";
    std::string sep;

    std::map<std::string, std::string> sorted(extra.begin(), extra.end());

    for (const auto &kv : sorted) {
      os << sep << kv.first << ": \"" << kv.second << "\"";
      sep = ", ";
    }
    os << "}";
  }

  if (!phoneme_codepoints.empty()) {
    os << ", phoneme_codepoints=[" << phoneme_codepoints.size()
       << " sentences]";
  }

  if (!tokens.empty()) {
    os << ", tokens=[" << tokens.size() << " sentences]";
  }

  os << ")";
  return os.str();
}

void OfflineTtsConfig::Register(ParseOptions *po) {
  model.Register(po);

  po->Register("tts-rule-fsts", &rule_fsts,
               "It not empty, it contains a list of rule FST filenames."
               "Multiple filenames are separated by a comma and they are "
               "applied from left to right. An example value: "
               "rule1.fst,rule2.fst,rule3.fst");

  po->Register("tts-rule-fars", &rule_fars,
               "It not empty, it contains a list of rule FST archive filenames."
               "Multiple filenames are separated by a comma and they are "
               "applied from left to right. An example value: "
               "rule1.far,rule2.far,rule3.far. Note that an *.far can contain "
               "multiple *.fst files");

  po->Register(
      "tts-max-num-sentences", &max_num_sentences,
      "Maximum number of sentences that we process at a time. "
      "This is to avoid OOM for very long input text. "
      "If you set it to -1, then we process all sentences in a single batch.");

  po->Register("tts-silence-scale", &silence_scale,
               "Duration of the pause is scaled by this number. So a smaller "
               "value leads to a shorter pause. Must be in [0.01, 10].");
}

// 'exists' resolves a rule file and 'validate_model' checks the model config,
// either against the file system or against a resource manager.
template <typename Exists, typename ValidateModel>
static bool ValidateOfflineTtsConfig(const OfflineTtsConfig &config,
                                     const Exists &exists,
                                     const ValidateModel &validate_model) {
  if (!config.rule_fsts.empty()) {
    std::vector<std::string> files;
    SplitStringToVector(config.rule_fsts, ",", false, &files);
    for (const auto &f : files) {
      if (!exists(f)) {
        SHERPA_ONNX_LOGE("Rule fst '%s' does not exist. ", f.c_str());
        return false;
      }
    }
  }

  if (!config.rule_fars.empty()) {
    std::vector<std::string> files;
    SplitStringToVector(config.rule_fars, ",", false, &files);
    for (const auto &f : files) {
      if (!exists(f)) {
        SHERPA_ONNX_LOGE("Rule far '%s' does not exist. ", f.c_str());
        return false;
      }
    }
  }

  if (!(config.silence_scale >= kMinSilenceScale &&
        config.silence_scale <= kMaxSilenceScale)) {
    SHERPA_ONNX_LOGE("--tts-silence-scale '%.3f' is not in [%.2f, %.2f]",
                     config.silence_scale, kMinSilenceScale, kMaxSilenceScale);
    return false;
  }

  return validate_model();
}

bool OfflineTtsConfig::Validate() const {
  return ValidateOfflineTtsConfig(
      *this, [](const std::string &p) -> bool { return FileExists(p); },
      [this]() -> bool { return model.Validate(); });
}

template <typename Manager>
bool OfflineTtsConfig::Validate(Manager *mgr) const {
  return ValidateOfflineTtsConfig(
      *this, [mgr](const std::string &p) -> bool { return FileExists(mgr, p); },
      [this, mgr]() -> bool { return model.Validate(mgr); });
}

#if __ANDROID_API__ >= 9
template bool OfflineTtsConfig::Validate(AAssetManager *mgr) const;
#endif

#if __OHOS__
template bool OfflineTtsConfig::Validate(NativeResourceManager *mgr) const;
#endif

std::string OfflineTtsConfig::ToString() const {
  std::ostringstream os;

  os << "OfflineTtsConfig(";
  os << "model=" << model.ToString() << ", ";
  os << "rule_fsts=\"" << rule_fsts << "\", ";
  os << "rule_fars=\"" << rule_fars << "\", ";
  os << "max_num_sentences=" << max_num_sentences << ", ";
  os << "silence_scale=" << silence_scale << ")";

  return os.str();
}

OfflineTts::OfflineTts(const OfflineTtsConfig &config)
    : impl_(OfflineTtsImpl::Create(config)) {}

template <typename Manager>
OfflineTts::OfflineTts(Manager *mgr, const OfflineTtsConfig &config)
    : impl_(OfflineTtsImpl::Create(mgr, config)) {}

OfflineTts::~OfflineTts() = default;

GeneratedAudio OfflineTts::Generate(
    const std::string &text, int64_t sid /*=0*/, float speed /*= 1.0*/,
    GeneratedAudioCallback callback /*= nullptr*/) const {
  GenerationConfig config;
  config.sid = static_cast<int32_t>(sid);
  config.speed = speed;
#if !defined(_WIN32)
  return impl_->Generate(text, config, std::move(callback));
#else
  if (IsUtf8(text)) {
    return impl_->Generate(text, config, std::move(callback));
  } else if (IsGB2312(text)) {
    auto utf8_text = Gb2312ToUtf8(text);
    static bool printed = false;
    if (!printed) {
      SHERPA_ONNX_LOGE(
          "Detected GB2312 encoded string! Converting it to UTF8.");
      printed = true;
    }
    return impl_->Generate(utf8_text, config, std::move(callback));
  } else {
    SHERPA_ONNX_LOGE(
        "Non UTF8 encoded string is received. You would not get expected "
        "results!");
    return impl_->Generate(text, config, std::move(callback));
  }
#endif
}

GeneratedAudio OfflineTts::Generate(
    const std::string &text, const std::string &prompt_text,
    const std::vector<float> &prompt_samples, int32_t sample_rate,
    float speed /*=1.0*/, int32_t num_steps /*=4*/,
    GeneratedAudioCallback callback /*=nullptr*/) const {
  GenerationConfig config;
  config.speed = speed;
  config.reference_audio = prompt_samples;
  config.reference_sample_rate = sample_rate;
  config.reference_text = prompt_text;
  config.num_steps = num_steps;
#if !defined(_WIN32)
  return impl_->Generate(text, config, std::move(callback));
#else
  static bool printed = false;
  auto utf8_text = text;
  if (IsGB2312(text)) {
    utf8_text = Gb2312ToUtf8(text);
    if (!printed) {
      SHERPA_ONNX_LOGE("Detected GB2312 encoded text! Converting it to UTF8.");
      printed = true;
    }
  }
  auto utf8_prompt_text = prompt_text;
  if (IsGB2312(prompt_text)) {
    utf8_prompt_text = Gb2312ToUtf8(prompt_text);
    if (!printed) {
      SHERPA_ONNX_LOGE(
          "Detected GB2312 encoded prompt text! Converting it to UTF8.");
      printed = true;
    }
  }
  config.reference_text = utf8_prompt_text;
  if (IsUtf8(utf8_text) && IsUtf8(utf8_prompt_text)) {
    return impl_->Generate(utf8_text, config, std::move(callback));
  } else {
    SHERPA_ONNX_LOGE(
        "Non UTF8 encoded string is received. You would not get expected "
        "results!");
    return impl_->Generate(utf8_text, config, std::move(callback));
  }
#endif
}

GeneratedAudio OfflineTts::Generate(
    const std::string &text, const GenerationConfig &config,
    GeneratedAudioCallback callback /*= nullptr*/) const {
  // phoneme_codepoints and tokens are mutually exclusive.
  //
  // This overload is the funnel for every caller that passes a
  // GenerationConfig: C++, Python and JNI call it directly, and the C API
  // calls tts->impl->Generate where impl is a std::unique_ptr<OfflineTts>, so
  // it lands here as well. The C API additionally pre-checks in
  // SherpaOnnxOfflineTtsGenerateInternal and returns nullptr (its own failure
  // convention), so C callers normally never reach this line. The deprecated
  // overloads above call impl_->Generate and skip this funnel, but they build
  // their own GenerationConfig with both fields empty and cannot trigger it.
  if (!config.phoneme_codepoints.empty() && !config.tokens.empty()) {
    SHERPA_ONNX_LOGE(
        "Both GenerationConfig.phoneme_codepoints and GenerationConfig.tokens "
        "are given. They are mutually exclusive; please set only one of them. "
        "Return an empty result.");
    return GeneratedAudio{{}, 0};
  }

#if !defined(_WIN32)
  return impl_->Generate(text, config, std::move(callback));
#else
  if (IsUtf8(text)) {
    return impl_->Generate(text, config, std::move(callback));
  } else if (IsGB2312(text)) {
    auto utf8_text = Gb2312ToUtf8(text);
    static bool printed = false;
    if (!printed) {
      SHERPA_ONNX_LOGE(
          "Detected GB2312 encoded string! Converting it to UTF8.");
      printed = true;
    }
    return impl_->Generate(utf8_text, config, std::move(callback));
  } else {
    SHERPA_ONNX_LOGE(
        "Non UTF8 encoded string is received. You would not get expected "
        "results!");
    return impl_->Generate(text, config, std::move(callback));
  }
#endif
}

int32_t OfflineTts::SampleRate() const { return impl_->SampleRate(); }

int32_t OfflineTts::NumSpeakers() const { return impl_->NumSpeakers(); }

std::string OfflineTts::Lang() const { return impl_->Lang(); }

bool OfflineTts::HasTextFrontend() const { return impl_->HasTextFrontend(); }

#if __ANDROID_API__ >= 9
template OfflineTts::OfflineTts(AAssetManager *mgr,
                                const OfflineTtsConfig &config);
#endif

#if __OHOS__
template OfflineTts::OfflineTts(NativeResourceManager *mgr,
                                const OfflineTtsConfig &config);
#endif

}  // namespace sherpa_onnx
