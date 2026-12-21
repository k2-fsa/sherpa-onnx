// sherpa-onnx/csrc/online-speaker-diarization.h
//
// Copyright (c)  2026  Xiaomi Corporation
// Copyright (c)  2026  Pingfeng Luo

#ifndef SHERPA_ONNX_CSRC_ONLINE_SPEAKER_DIARIZATION_H_
#define SHERPA_ONNX_CSRC_ONLINE_SPEAKER_DIARIZATION_H_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "sherpa-onnx/csrc/online-stream.h"
#include "sherpa-onnx/csrc/parse-options.h"

namespace sherpa_onnx {

struct OnlineSpeakerDiarizationConfig {
  std::string model;
  // Full step in ms, excluding lookahead. Zero selects the model default.
  // Nemotron 3: latency_ms = chunk_size_ms + 80 * right_context_frames.
  int32_t chunk_size_ms = 0;
  int32_t num_threads = 1;
  bool debug = false;
  std::string provider = "cpu";

  void Register(ParseOptions *po);
  bool Validate() const;
  std::string ToString() const;
};

struct OnlineSpeakerDiarizationResult {
  int64_t start_frame = 0;
  float frame_shift = 0;
  int32_t num_speaker_slots = 0;
  std::vector<uint8_t> speaker_activity;

  int32_t NumFrames() const {
    if (num_speaker_slots <= 0) {
      return 0;
    }
    return speaker_activity.size() / ((num_speaker_slots + 7) / 8);
  }
};

class DiarizationStreamState {
 public:
  ~DiarizationStreamState();
  void AcceptWaveform(int32_t sample_rate, const float *samples, int32_t n);
  void InputFinished();

 private:
  friend class OnlineSpeakerDiarization;
  class Impl;
  explicit DiarizationStreamState(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

class OnlineSpeakerDiarization {
 public:
  explicit OnlineSpeakerDiarization(
      const OnlineSpeakerDiarizationConfig &config);

  template <typename Manager>
  OnlineSpeakerDiarization(Manager *mgr,
                           const OnlineSpeakerDiarizationConfig &config);

  int32_t SampleRate() const;
  std::unique_ptr<OnlineStream> CreateStream() const;
  bool IsReady(const OnlineStream *stream) const;
  // Decode one window. Drain all ready windows again after InputFinished().
  void DecodeStream(const OnlineStream *stream) const;
  OnlineSpeakerDiarizationResult GetResult(const OnlineStream *stream) const;
  // The last decoded block is valid until the next decode, reset or destruction
  // of this stream. Copy it to retain the activity beyond that point.
  const OnlineSpeakerDiarizationResult &GetResultView(
      const OnlineStream *stream) const;
  void Reset(const OnlineStream *stream) const;

 private:
  DiarizationStreamState::Impl &GetState(const OnlineStream *stream) const;
  class Impl;
  std::shared_ptr<Impl> impl_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_ONLINE_SPEAKER_DIARIZATION_H_
