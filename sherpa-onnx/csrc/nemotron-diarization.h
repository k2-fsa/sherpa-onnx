// sherpa-onnx/csrc/nemotron-diarization.h
//
// Copyright (c)  2026  Xiaomi Corporation
// Copyright (c)  2026  Pingfeng Luo

#ifndef SHERPA_ONNX_CSRC_NEMOTRON_DIARIZATION_H_
#define SHERPA_ONNX_CSRC_NEMOTRON_DIARIZATION_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "sherpa-onnx/csrc/offline-speaker-diarization-result.h"

namespace sherpa_onnx::nemotron_diarization {

constexpr int32_t kSpeakers = 8;
constexpr int32_t kSampleRate = 16000;
constexpr int32_t kHidden = 512;
constexpr int32_t kFactor = 8;
constexpr int32_t kHop = 160;
constexpr int32_t kFft = 512;
constexpr int32_t kWinLength = 400;
constexpr int32_t kChunk = 340;
constexpr int32_t kLookahead = 40;
constexpr int32_t kCache = 264;
constexpr int32_t kFifo = 40;
constexpr int32_t kMelBins = 128;

struct Profile {
  int32_t chunk = 0;
  int32_t right = 0;
  int32_t fifo = 0;
  int32_t update = 0;

  int32_t WindowFrames() const { return (chunk + right) * kFactor; }
  int32_t CommittedFrames() const { return chunk * kFactor; }
  int32_t WindowSamples(bool first) const;
};

constexpr Profile kLongProfile{kChunk, kLookahead, kFifo, 300};

Profile GetProfile(int32_t chunk_size_ms);
// Convert one model logit row into an activity mask.
uint8_t ActivityMask(const float *logits, float logit_threshold = 0);

// All lengths are in 10 ms frames. The padded final window may include one
// masked frame. Only committed frames advance the recording position.
struct Chunk {
  int32_t frames = 0;
  int32_t valid = 0;
  int32_t commit = 0;
  bool update_cache = false;
};

class StreamingDiarizer {
 public:
  explicit StreamingDiarizer(Profile profile);
  virtual ~StreamingDiarizer() = default;
  void AcceptWaveform(const float *audio, int32_t count);
  void InputFinished();
  void CheckNotFailed() const;
  bool IsReady() const;
  std::vector<uint8_t> Decode();

 protected:
  void Reset();

 private:
  virtual void RunChunk(const Chunk &chunk, std::vector<float> window,
                        std::vector<uint8_t> *output) = 0;
  size_t Pending() const { return audio_.size() - offset_; }
  int32_t WindowSamples() const { return profile_.WindowSamples(offset_ == 0); }

  // Retain the left half of the centered FFT plus one preemphasis sample,
  // rounded up to a whole hop to preserve the frame grid.
  static constexpr int32_t kHistory = (kFft / 2 / kHop + 1) * kHop;
  Profile profile_;
  std::vector<float> audio_;
  size_t offset_ = 0;
  bool failed_ = false;
  bool finished_ = false;
};

std::vector<float> PrepareWindow(const float *samples, int32_t count,
                                 int32_t first_frame, int32_t frames);

using Probabilities = std::array<float, kSpeakers>;
std::vector<int32_t> SelectFrames(const std::vector<Probabilities> &probs);

class SpeakerCache {
 public:
  explicit SpeakerCache(Profile profile) : profile_(profile) {}
  void Update(const float *embeds, const float *logits, const float *silence);
  int32_t Size() const { return context_.size() / kHidden; }
  int32_t Cached() const { return cached_; }
  float *Data() { return context_.data(); }

 private:
  Profile profile_;
  int32_t cached_ = 0;
  std::vector<Probabilities> saved_;
  std::vector<float> context_;
};

class Segments {
 public:
  void Accept(const std::vector<uint8_t> &masks);
  OfflineSpeakerDiarizationResult Finish(int32_t samples, float min_on,
                                         float min_off) const;

 private:
  void AcceptFrame(uint8_t mask);
  struct Interval {
    int32_t begin = 0;
    int32_t end = 0;
  };
  std::array<std::vector<Interval>, kSpeakers> turns_;
  int32_t position_ = 0;
};

}  // namespace sherpa_onnx::nemotron_diarization

#endif  // SHERPA_ONNX_CSRC_NEMOTRON_DIARIZATION_H_
