// sherpa-onnx/csrc/nemotron-diarization.cc
//
// Copyright (c)  2026  Xiaomi Corporation
// Copyright (c)  2026  Pingfeng Luo

#include "sherpa-onnx/csrc/nemotron-diarization.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace sherpa_onnx::nemotron_diarization {

Profile GetProfile(int32_t chunk_size_ms) {
  switch (chunk_size_ms) {
    case 240:
      return {3, 1, 264, 222};
    case 480:
      return {6, 2, 264, 222};
    case 0:
    case 720:
      return {9, 4, 264, 222};
    case 27200:
      return kLongProfile;
    default:
      throw std::invalid_argument(
          "Expected Nemotron chunk size 0, 240, 480, 720 or 27200 ms");
  }
}

int32_t Profile::WindowSamples(bool first) const {
  // The processor centers the first window. Later streaming packets start
  // half an FFT before the frame cursor, within the retained history.
  if (first || chunk == kChunk) {
    return (WindowFrames() - 1) * kHop + kWinLength / 2;
  }
  return WindowFrames() * kHop + kWinLength - kFft / 2;
}

static Chunk PlanChunk(const Profile &profile, int32_t samples, bool full) {
  const int32_t valid = samples / kHop;
  if (profile.chunk == kChunk) {
    // The 30.4 s profile follows the full-recording encoder, including the
    // masked final STFT frame and a fixed upper bound on committed frames.
    const int32_t frames = std::min(profile.WindowFrames(), valid + 1);
    const int32_t commit = std::min(profile.CommittedFrames(), valid);
    return {frames, valid, commit, valid > commit};
  }

  // The streaming processor trims masked frames and removes lookahead on
  // the final short packet, so all its valid frames belong to this step.
  return {valid, valid, full ? profile.CommittedFrames() : valid, full};
}

StreamingDiarizer::StreamingDiarizer(Profile profile) : profile_(profile) {
  audio_.reserve(kHistory + profile_.WindowSamples(false));
}

void StreamingDiarizer::Reset() {
  audio_.clear();
  offset_ = 0;
  failed_ = false;
  finished_ = false;
}

void StreamingDiarizer::CheckNotFailed() const {
  if (failed_) {
    throw std::runtime_error(
        "Diarization failed. Reset the stream for a new recording.");
  }
}

void StreamingDiarizer::AcceptWaveform(const float *audio, int32_t count) {
  CheckNotFailed();
  if (finished_ || count < 0 || (count > 0 && !audio)) {
    throw std::invalid_argument("Invalid samples or finished Nemotron stream");
  }
  if (count == 0) {
    return;
  }

  if (!std::all_of(audio, audio + count,
                   [](float sample) { return std::isfinite(sample); })) {
    throw std::invalid_argument("Expected finite audio samples");
  }
  audio_.insert(audio_.end(), audio, audio + count);
}

void StreamingDiarizer::InputFinished() {
  CheckNotFailed();
  finished_ = true;
}

bool StreamingDiarizer::IsReady() const {
  CheckNotFailed();
  return Pending() >= (finished_ ? 1u : WindowSamples());
}

std::vector<uint8_t> StreamingDiarizer::Decode() {
  if (!IsReady()) {
    throw std::logic_error("Diarization stream is not ready");
  }

  // Limit the centered FFT to the same right context for every packet size.
  const int32_t window_samples = WindowSamples();
  const int32_t available = std::min<size_t>(Pending(), window_samples);
  const auto chunk =
      PlanChunk(profile_, available, available == window_samples);
  std::vector<uint8_t> output;
  output.reserve(chunk.commit + 1);
  if (chunk.commit > 0) {
    const int32_t history = std::min<size_t>(offset_, kHistory);
    auto window =
        PrepareWindow(audio_.data() + offset_ - history, history + available,
                      history / kHop, chunk.frames);
    try {
      RunChunk(chunk, std::move(window), &output);
    } catch (...) {
      failed_ = true;
      throw;
    }
    offset_ += chunk.commit * kHop;
  }

  // A started but incomplete final hop has no valid model prediction.
  if (finished_ && Pending() > 0 && Pending() < kHop) {
    output.push_back(0);
    offset_ = audio_.size();
  }

  // Amortize compaction when a single packet spans many windows.
  if (offset_ > kHistory && offset_ >= Pending()) {
    audio_.erase(audio_.begin(), audio_.begin() + (offset_ - kHistory));
    offset_ = kHistory;
  }
  return output;
}

std::vector<float> PrepareWindow(const float *samples, int32_t count,
                                 int32_t first_frame, int32_t frames) {
  const int64_t start = static_cast<int64_t>(first_frame) * kHop - kFft / 2;
  const int32_t size = (frames - 1) * kHop + kFft;
  std::vector<float> window(size);
  const int64_t end = std::min<int64_t>(count, start + size);
  for (int64_t index = std::max<int64_t>(0, start); index < end; ++index) {
    const float previous = index == 0 ? 0 : samples[index - 1];
    // Match the two float32 operations in the reference preprocessor.
    const float scaled = 0.97f * previous;
    window[index - start] = samples[index] - scaled;
  }
  return window;
}

std::vector<int32_t> SelectFrames(const std::vector<Probabilities> &probs) {
  const int32_t count = probs.size();
  const int32_t stride = count + 1;
  const float infinity = std::numeric_limits<float>::infinity();
  std::vector<float> scores(kSpeakers * stride, -infinity);
  const float boost = std::log(2.0f);
  constexpr int32_t kBudget = kCache / kSpeakers - 1;

  // Score each speaker against the joint inactivity of the other speakers.
  for (int32_t frame = 0; frame < count; ++frame) {
    Probabilities complements;
    float sum = 0;
    for (int32_t speaker = 0; speaker < kSpeakers; ++speaker) {
      complements[speaker] =
          std::log(std::max(0.25f, 1 - probs[frame][speaker]));
      sum += complements[speaker];
    }
    for (int32_t speaker = 0; speaker < kSpeakers; ++speaker) {
      const float prob = probs[frame][speaker];
      if (prob > 0.5f) {
        scores[speaker * stride + frame] =
            std::log(prob) - complements[speaker] + sum + boost;
      }
    }
  }

  auto higher = [&scores](int32_t left, int32_t right) {
    if (scores[left] == scores[right]) {
      return left < right;
    }
    return scores[left] > scores[right];
  };

  std::vector<int32_t> order(count);
  for (int32_t speaker = 0; speaker < kSpeakers; ++speaker) {
    const int32_t base = speaker * stride;
    auto begin = scores.begin() + base;
    const auto positive = std::count_if(begin, begin + count,
                                        [](float score) { return score > 0; });
    for (int32_t frame = 0; frame < count; ++frame) {
      float &score = scores[base + frame];
      if (positive >= kBudget / 2 && score <= 0) {
        score = -infinity;
      } else if (frame >= kCache) {
        score += 0.05f;
      }
    }
    std::iota(order.begin(), order.end(), base);
    // The strong boost preserves rank, so one sort suffices for both boosts.
    const int32_t weak = std::min(count, kBudget * 3 / 2);
    std::partial_sort(order.begin(), order.begin() + weak, order.end(), higher);
    for (int32_t rank = 0; rank < weak; ++rank) {
      if (rank < kBudget * 3 / 4) {
        scores[order[rank]] += 2 * boost;
      }
      scores[order[rank]] += boost;
    }
    scores[base + count] = infinity;
  }

  // Select globally, then restore speaker-major order. The last index of
  // each speaker is a mandatory silence anchor, also used for empty slots.
  order.resize(scores.size());
  std::iota(order.begin(), order.end(), 0);
  const auto keep = std::min<size_t>(order.size(), kCache);
  std::partial_sort(order.begin(), order.begin() + keep, order.end(), higher);
  order.resize(kCache, scores.size());
  for (auto &index : order) {
    if (index < static_cast<int32_t>(scores.size()) &&
        scores[index] == -infinity) {
      index = scores.size();
    }
  }
  std::sort(order.begin(), order.end());
  for (auto &index : order) {
    index =
        index == static_cast<int32_t>(scores.size()) ? count : index % stride;
  }
  return order;
}

void SpeakerCache::Update(const float *embeds, const float *logits,
                          const float *silence) {
  const int32_t end = Size() + profile_.chunk;
  const int32_t fifo = end - cached_;
  if (fifo <= profile_.fifo) {
    context_.insert(context_.end(), embeds + Size() * kHidden,
                    embeds + end * kHidden);
    return;
  }

  const int32_t popped =
      std::min(fifo, std::max(profile_.update, fifo - profile_.fifo));
  const int32_t candidates = cached_ + popped;
  if (candidates <= kCache) {
    context_.assign(embeds, embeds + end * kHidden);
    cached_ = candidates;
    return;
  }

  std::vector<Probabilities> probs = saved_;
  probs.resize(candidates);
  for (int32_t frame = saved_.size(); frame < candidates; ++frame) {
    for (int32_t sub = 0; sub < kFactor; ++sub) {
      const float *row = logits + (frame * kFactor + sub) * kSpeakers;
      for (int32_t speaker = 0; speaker < kSpeakers; ++speaker) {
        const float value = row[speaker];
        const float exp = std::exp(-std::abs(value));
        probs[frame][speaker] +=
            (value >= 0 ? 1.0f : exp) / (1 + exp) / kFactor;
      }
    }
  }

  const auto selected = SelectFrames(probs);
  saved_.resize(kCache);
  cached_ = kCache;
  const int32_t remaining = end - candidates;
  context_.resize((kCache + remaining) * kHidden);
  for (int32_t slot = 0; slot < kCache; ++slot) {
    const int32_t frame = selected[slot];
    const bool pad = frame == candidates;
    saved_[slot] = pad ? Probabilities{} : probs[frame];
    const float *source = pad ? silence : embeds + frame * kHidden;
    std::copy_n(source, kHidden, context_.data() + slot * kHidden);
  }
  std::copy_n(embeds + candidates * kHidden, remaining * kHidden,
              context_.data() + kCache * kHidden);
}

uint8_t ActivityMask(const float *logits, float logit_threshold /*= 0*/) {
  uint8_t mask = 0;
  for (int32_t slot = 0; slot < kSpeakers; ++slot) {
    if (logits[slot] > logit_threshold) {
      mask |= 1u << slot;
    }
  }
  return mask;
}

void Segments::Accept(const std::vector<uint8_t> &masks) {
  for (uint8_t mask : masks) {
    AcceptFrame(mask);
  }
}

void Segments::AcceptFrame(uint8_t mask) {
  for (int32_t speaker = 0; speaker < kSpeakers; ++speaker) {
    if (mask & (1u << speaker)) {
      auto &turns = turns_[speaker];
      if (turns.empty() || turns.back().end != position_) {
        turns.push_back({position_, position_});
      }
      turns.back().end = position_ + 1;
    }
  }
  ++position_;
}

OfflineSpeakerDiarizationResult Segments::Finish(int32_t samples, float min_on,
                                                 float min_off) const {
  OfflineSpeakerDiarizationResult result;
  int32_t speaker_id = 0;
  for (const auto &turns : turns_) {
    bool emitted = false;
    for (size_t index = 0; index < turns.size();) {
      auto turn = turns[index++];
      while (index < turns.size() &&
             (turns[index].begin - turn.end) / 100.0f < min_off) {
        turn.end = turns[index++].end;
      }
      const int64_t start = static_cast<int64_t>(turn.begin) * kHop;
      const int64_t end =
          std::min<int64_t>(samples, static_cast<int64_t>(turn.end) * kHop);
      if (end > start && (end - start) / 16000.0f >= min_on) {
        result.Add({start / 16000.0f, end / 16000.0f, speaker_id});
        emitted = true;
      }
    }
    if (emitted) {
      ++speaker_id;
    }
  }
  return result;
}

}  // namespace sherpa_onnx::nemotron_diarization
