// sherpa-onnx/csrc/voice-activity-detector.h
//
// Copyright (c)  2023  Xiaomi Corporation
#ifndef SHERPA_ONNX_CSRC_VOICE_ACTIVITY_DETECTOR_H_
#define SHERPA_ONNX_CSRC_VOICE_ACTIVITY_DETECTOR_H_

#include <memory>
#include <vector>

#include "sherpa-onnx/csrc/vad-model-config.h"
#include "sherpa-onnx/csrc/vad-stream-state.h"

namespace sherpa_onnx {

class OnlineStream;

class VoiceActivityDetector {
 public:
  explicit VoiceActivityDetector(const VadModelConfig &config,
                                 float buffer_size_in_seconds = 60);

  template <typename Manager>
  VoiceActivityDetector(Manager *mgr, const VadModelConfig &config,
                        float buffer_size_in_seconds = 60);

  ~VoiceActivityDetector();

  void AcceptWaveform(const float *samples, int32_t n);
  float Compute(const float *samples, int32_t n);

  // The VAD model is shared among the created streams, so several streams
  // can be processed with one model in memory. The VAD state of each
  // stream is kept inside the stream, and the samples of
  // AcceptWaveform() above feed an internal default stream, so the two
  // APIs never share a stream's state. Feed a stream with
  // stream->AcceptWaveform(), drive it with IsReady()/Process(), and read
  // its speech segments with the stream variants of Empty()/Front()/Pop()
  // below. Call Flush(stream) at the end of input to finish the stream,
  // process remaining windows, and finalize speech.
  // Only pass a stream to the detector that created it. Stream methods
  // throw std::invalid_argument for null, non-VAD, or foreign streams.
  //
  // Threading: different streams of one detector may be driven from
  // different threads. Process() and Flush() hold a detector-level lock
  // while they run, so calls using the shared model are serialized.
  // Reset() only locks the stream being reset. AcceptWaveform() and the
  // other per-stream accessors take a per-stream lock, so one thread can feed
  // a stream while another thread processes it. No extra locking is
  // required for feeding and processing. The one thing the locks do not
  // cover is the caller's use of the reference returned by
  // Front(stream): the lock is released when Front() returns, and
  // Reset(stream), Pop(stream), and Clear(stream) destroy the segment
  // that reference points to and may run on another thread while the
  // reference is still in use, so synchronize those calls with reading
  // the segment yourself.
  std::unique_ptr<OnlineStream> CreateStream() const;

  // Return true if the number of samples in the stream is >= window_size.
  // Return false otherwise.
  bool IsReady(const OnlineStream *stream) const;

  // Only process samples of a window size. If IsReady() returns false, do
  // nothing.
  void Process(const OnlineStream *stream) const;

  bool Empty() const;
  // Do nothing if the queue is empty.
  void Pop();
  void Clear();

  // Return an empty segment (start == -1) if Empty() returns true.
  //
  // The returned reference is valid until the next call to any
  // methods of VoiceActivityDetector.
  const SpeechSegment &Front() const;

  bool IsSpeechDetected() const;

  // It is empty if IsSpeechDetected() returns false
  SpeechSegment CurrentSpeechSegment() const;

  void Reset() const;

  // At the end of the utterance, you can invoke this method so that
  // the last speech segment can be detected.
  void Flush() const;

  const VadModelConfig &GetConfig() const;

  // The sample rate used internally by the loaded VAD model. Input audio is
  // resampled to this rate when necessary.
  int32_t SampleRate() const;

  // The following methods operate on a stream created with CreateStream()
  // and mirror the corresponding methods above.

  bool Empty(const OnlineStream *stream) const;
  // Do nothing if the stream queue is empty.
  void Pop(const OnlineStream *stream);
  void Clear(const OnlineStream *stream) const;

  // Return an empty segment (start == -1) if Empty(stream) returns true.
  //
  // The returned reference is valid until the next call to
  // Pop(stream), Clear(stream), or Reset(stream) for that stream. If
  // the stream is used from several threads, synchronize those calls
  // with your use of the reference; see the threading note above
  // CreateStream().
  const SpeechSegment &Front(const OnlineStream *stream) const;

  bool IsSpeechDetected(const OnlineStream *stream) const;

  SpeechSegment CurrentSpeechSegment(const OnlineStream *stream) const;

  void Reset(const OnlineStream *stream) const;

  // Finish input, process remaining windows, and finalize the last segment.
  // Calls InputFinished() internally. Further audio is ignored with a warning
  // until Reset(stream) is called. Retrieve queued segments with Front()/Pop().
  void Flush(const OnlineStream *stream) const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_VOICE_ACTIVITY_DETECTOR_H_
