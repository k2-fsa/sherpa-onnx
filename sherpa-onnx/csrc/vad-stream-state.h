// sherpa-onnx/csrc/vad-stream-state.h
//
// Copyright (c)  2026  sainimal1ba-hue
#ifndef SHERPA_ONNX_CSRC_VAD_STREAM_STATE_H_
#define SHERPA_ONNX_CSRC_VAD_STREAM_STATE_H_

#include <memory>
#include <mutex>
#include <queue>
#include <vector>

#include "sherpa-onnx/csrc/circular-buffer.h"
#include "sherpa-onnx/csrc/vad-model-config.h"
#include "sherpa-onnx/csrc/vad-model.h"

namespace knf {
class LinearResample;
}  // namespace knf

namespace sherpa_onnx {

struct SpeechSegment {
  // Start of this segment on the VAD model-rate timeline, in samples.
  //
  // It is an absolute position and keeps increasing during the lifetime of
  // the detector, so it is 64-bit. 2^63 samples is about 18 million years
  // at 16 kHz.
  //
  // It is -1 if this segment is not valid.
  int64_t start = -1;
  std::vector<float> samples;
};

// The per-stream state of a VoiceActivityDetector.
//
// A VoiceActivityDetector shares its model among the streams it creates,
// so everything that changes as windows are processed lives here: the
// samples waiting to be processed, the model state carried between
// windows, and the speech segments found so far. Each stream is
// processed independently, so one detector can serve several audio inputs.
//
// Every method takes an internal lock, so one thread can feed a stream
// while another processes it. The detector serializes the shared model
// across its streams, so different streams of one detector can be
// processed from different threads as well.
class VadStreamState {
 public:
  VadStreamState(const VadModelConfig &config, int32_t sample_rate,
                 float buffer_size_in_seconds,
                 std::shared_ptr<const void> owner = nullptr);
  ~VadStreamState();

  bool IsOwnedBy(const std::shared_ptr<const void> &owner) const {
    return owner_ == owner;
  }

  // The VAD sample rate the accepted samples are converted to.
  int32_t ExpectedSampleRate() const { return sample_rate_; }

  // Resample `waveform` to the VAD sample rate if needed and buffer it.
  //
  // @param sampling_rate The sampling_rate of the input waveform. If it
  //                      does not equal the VAD sample rate, we do
  //                      resampling inside.
  // @param waveform Pointer to a 1-D array of size n. It must be
  //                 normalized to the range [-1, 1].
  // @param n Number of entries in waveform
  void AcceptWaveform(int32_t sampling_rate, const float *waveform, int32_t n);

  // Flush the resampler once, making its last samples available to Process().
  // After this call, samples are ignored with a warning until Reset().
  void InputFinished();

  // Return true if the number of samples in the stream is >= the model's
  // window size. Return false otherwise.
  bool IsReady(const VadModel *model) const;

  // Process one window of samples with `model`. If IsReady() returns
  // false, do nothing.
  void Process(VadModel *model);

  // The raw speech probability of one window, computed through this
  // stream's state like Process() computes it.
  float Compute(VadModel *model, const float *samples, int32_t n);

  // Process any remaining windows and save the speech segment that is
  // still open, if any.
  void Flush(VadModel *model);

  // Drop the buffered samples, the model state, and the segments, so
  // the stream can be used as a fresh one.
  void Reset();

  bool Empty() const {
    std::scoped_lock lock(mutex_);
    return segments_.empty();
  }

  // Do nothing if the queue is empty.
  void Pop() {
    std::scoped_lock lock(mutex_);
    if (!segments_.empty()) {
      segments_.pop();
    }
  }

  void Clear() {
    std::scoped_lock lock(mutex_);
    std::queue<SpeechSegment>().swap(segments_);
  }

  // Return an empty segment (start == -1) if the queue is empty.
  //
  // The returned reference is valid until the next call to any methods
  // of this class.
  const SpeechSegment &Front() const;

  bool IsSpeechDetected() const {
    std::scoped_lock lock(mutex_);
    return start_ != -1;
  }

  // It is empty if IsSpeechDetected() returns false
  SpeechSegment CurrentSpeechSegment() const {
    std::scoped_lock lock(mutex_);
    return cur_segment_;
  }

 private:
  friend class VadStreamStateTestPeer;

  bool IsReadyLocked(const VadModel *model) const;

  void ProcessLocked(VadModel *model);

  void FlushResamplerLocked();

  const std::shared_ptr<const void> owner_;
  bool input_finished_ = false;

  // The samples received so far and not processed yet. The consumed
  // prefix before read_pos_ is erased in bulk once it reaches half of
  // the buffer, so draining a large backlog stays linear. The unprocessed
  // range is shorter than a window when IsReady() returns false.
  std::vector<float> samples_;
  int64_t read_pos_ = 0;

  std::unique_ptr<knf::LinearResample> resampler_;

  VadModelState model_state_;

  std::queue<SpeechSegment> segments_;

  // it is empty if no speech is detected
  SpeechSegment cur_segment_;

  CircularBuffer buffer_;

  VadModelConfig config_;

  int32_t sample_rate_;

  int32_t max_utterance_length_ = -1;  // in samples

  int64_t start_ = -1;

  // Guards all members above. OnlineStream::AcceptWaveform() appends to
  // samples_ while VoiceActivityDetector::Process() consumes it, possibly
  // from different threads.
  mutable std::mutex mutex_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_VAD_STREAM_STATE_H_
