// sherpa-onnx/csrc/online-stream.h
//
// Copyright (c)  2023  Xiaomi Corporation

#ifndef SHERPA_ONNX_CSRC_ONLINE_STREAM_H_
#define SHERPA_ONNX_CSRC_ONLINE_STREAM_H_

#include <memory>
#include <string>
#include <vector>

#include "fst/fst.h"
#include "kaldi-decoder/csrc/faster-decoder.h"
#include "onnxruntime_cxx_api.h"  // NOLINT
#include "sherpa-onnx/csrc/context-graph.h"
#include "sherpa-onnx/csrc/features.h"
#include "sherpa-onnx/csrc/online-ctc-decoder.h"
#include "sherpa-onnx/csrc/online-paraformer-decoder.h"
#include "sherpa-onnx/csrc/online-stream-state.h"
#include "sherpa-onnx/csrc/online-transducer-decoder.h"
#include "sherpa-onnx/csrc/vad-stream-state.h"

namespace sherpa_onnx {

struct TransducerKeywordResult;
struct KaldiStreamState;
#if SHERPA_ONNX_ENABLE_SPEAKER_DIARIZATION
class DiarizationStreamState;
#endif

class OnlineStream {
 public:
  explicit OnlineStream(const FeatureExtractorConfig &config = {},
                        ContextGraphPtr context_graph = nullptr);

  virtual ~OnlineStream();

  /**
     @param sampling_rate The sampling_rate of the input waveform. If it does
                          not equal to  config.sampling_rate, we will do
                          resampling inside.
     @param waveform Pointer to a 1-D array of size n. It must be normalized to
                     the range [-1, 1].
     @param n Number of entries in waveform
   */
  void AcceptWaveform(int32_t sampling_rate, const float *waveform,
                      int32_t n) const;

  /**
   * InputFinished() tells the class you won't be providing any
   * more waveform.  This will help flush out the last frame or two
   * of features, in the case where snip-edges == false; it also
   * affects the return value of IsLastFrame().
   *
   * For a VAD stream, this releases the resampler tail without computing
   * ASR features. Further audio is ignored with a warning until reset.
   * VoiceActivityDetector::Flush(stream) calls this internally and also
   * processes remaining windows and finalizes the last speech segment.
   */
  void InputFinished() const;

  int32_t NumFramesReady() const;

  /** Note: IsLastFrame() will only ever return true if you have called
   * InputFinished() (and this frame is the last frame).
   */
  bool IsLastFrame(int32_t frame) const;

  /** Get n frames starting from the given frame index.
   *
   * @param frame_index  The starting frame index, relative to the last Reset().
   *                     It may be negative to read retained left context; the
   *                     caller must not request frames already discarded by
   *                     an earlier GetFrames() call.
   * @param n  Number of frames to get.
   * @return Return a 2-D tensor of shape (n, feature_dim).
   *         which is flattened into a 1-D vector (flattened in row major)
   */
  std::vector<float> GetFrames(int32_t frame_index, int32_t n) const;

  // Internal buffered NeMo feature extraction; indices are segment-relative.
  std::vector<float> GetBufferedFeatures(int32_t frame_index, int32_t n,
                                         bool is_final,
                                         int32_t *start_sample_offset) const;

  int32_t NumTrailingSamples() const;

  void Reset();

  int32_t FeatureDim() const;

  // Return a reference to the number of processed frames so far
  // before subsampling..
  // Initially, it is 0. It is always less than NumFramesReady().
  //
  // The returned reference is valid as long as this object is alive.
  int32_t &GetNumProcessedFrames();  // It's reset after calling Reset()

  int32_t GetNumFramesSinceStart() const;

  int32_t &GetCurrentSegment();

  void SetResult(const OnlineTransducerDecoderResult &r);
  OnlineTransducerDecoderResult &GetResult();

  void SetKeywordResult(const TransducerKeywordResult &r);
  TransducerKeywordResult &GetKeywordResult(bool remove_duplicates = false);

  void SetCtcResult(const OnlineCtcDecoderResult &r);
  OnlineCtcDecoderResult &GetCtcResult();

  void SetParaformerResult(const OnlineParaformerDecoderResult &r);
  OnlineParaformerDecoderResult &GetParaformerResult();

  void SetStates(std::vector<Ort::Value> states);
  std::vector<Ort::Value> &GetStates();

  void SetQnnStates(std::vector<OnlineStreamStateTensor> states);
  std::vector<OnlineStreamStateTensor> &GetQnnStates();

  void SetQnnResult(const OnlineTransducerDecoderResultNoOrt &r);
  OnlineTransducerDecoderResultNoOrt &GetQnnResult();

  void SetNeMoDecoderStates(std::vector<Ort::Value> decoder_states);
  void SetNeMoDecoderOut(Ort::Value decoder_out);

  std::vector<Ort::Value> &GetNeMoDecoderStates();
  Ort::Value &GetNeMoDecoderOut();

  /**
   * Get the context graph corresponding to this stream.
   *
   * @return Return the context graph for this stream.
   */
  const ContextGraphPtr &GetContextGraph() const;

  // for online ctc decoder
  //
  // graph is kept alive as long as decoder. Leave it empty if the graph of
  // decoder is owned by the recognizer. graph_filename is the value of the
  // option "decoding_graph" that decoder was created for.
  void SetFasterDecoder(
      std::unique_ptr<kaldi_decoder::FasterDecoder> decoder,
      std::shared_ptr<const fst::Fst<fst::StdArc>> graph = nullptr,
      const std::string &graph_filename = "");
  const std::string &GetDecodingGraphFilename() const;
  kaldi_decoder::FasterDecoder *GetFasterDecoder() const;
  int32_t &GetFasterDecoderProcessedFrames();

  // for streaming kaldi nnet3 (vosk ONNX) models
  void SetKaldiStreamState(std::shared_ptr<KaldiStreamState> state);
  std::shared_ptr<KaldiStreamState> GetKaldiStreamState() const;

  // for streaming paraformer
  std::vector<float> &GetParaformerFeatCache();
  std::vector<float> &GetParaformerEncoderOutCache();
  std::vector<float> &GetParaformerAlphaCache();

  // Generic per-stream option mechanism (key-value string pairs).
  void SetOption(const std::string &key, const std::string &value);
  bool HasOption(const std::string &key) const;

  // Returns the value for the given key, or an empty string if the key
  // does not exist. No exception is thrown for missing keys.
  const std::string &GetOption(const std::string &key) const;
  int32_t GetOptionInt(const std::string &key, int32_t default_value = 0) const;
  float GetOptionFloat(const std::string &key,
                       float default_value = 0.0f) const;

  // The per-stream state of a VoiceActivityDetector, set by
  // VoiceActivityDetector::CreateStream(). While it is set, samples
  // passed to AcceptWaveform() are buffered for the VAD instead of being
  // converted to features.
  //
  // The stream is passed as a const pointer to the VAD methods, so the
  // state is returned as a mutable pointer: the detector updates it while
  // processing the stream.
  void SetVadStreamState(std::unique_ptr<VadStreamState> state);
  VadStreamState *GetVadStreamState() const;

 private:
#if SHERPA_ONNX_ENABLE_SPEAKER_DIARIZATION
  friend class OnlineSpeakerDiarization;
  void SetDiarizationStreamState(std::unique_ptr<DiarizationStreamState> state);
  DiarizationStreamState *GetDiarizationStreamState() const;
#endif

  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_ONLINE_STREAM_H_
