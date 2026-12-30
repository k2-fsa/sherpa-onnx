// sherpa-onnx/csrc/online-stream.cc
//
// Copyright (c)  2023  Xiaomi Corporation
// Copyright (c)  2026  Julian Pscheid
#include "sherpa-onnx/csrc/online-stream.h"

#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/features.h"
#include "sherpa-onnx/csrc/kaldi-stream-state.h"
#if SHERPA_ONNX_ENABLE_SPEAKER_DIARIZATION
#include "sherpa-onnx/csrc/online-speaker-diarization.h"
#endif
#include "sherpa-onnx/csrc/text-utils.h"
#include "sherpa-onnx/csrc/transducer-keyword-decoder.h"

namespace sherpa_onnx {

class OnlineStream::Impl {
 public:
  explicit Impl(const FeatureExtractorConfig &config,
                ContextGraphPtr context_graph)
      : feat_extractor_(config), context_graph_(std::move(context_graph)) {}

  void AcceptWaveform(int32_t sampling_rate, const float *waveform, int32_t n) {
#if SHERPA_ONNX_ENABLE_SPEAKER_DIARIZATION
    if (diarization_stream_state_) {
      diarization_stream_state_->AcceptWaveform(sampling_rate, waveform, n);
      return;
    }
#endif
    std::scoped_lock lock(mutex_);
    if (vad_stream_state_) {
      vad_stream_state_->AcceptWaveform(sampling_rate, waveform, n);
      return;
    }
    feat_extractor_.AcceptWaveform(sampling_rate, waveform, n);
  }

  void SetVadStreamState(std::unique_ptr<VadStreamState> state) {
    vad_stream_state_ = std::move(state);
  }

  VadStreamState *GetVadStreamState() const {
    return vad_stream_state_.get();
  }

  void InputFinished() const {
#if SHERPA_ONNX_ENABLE_SPEAKER_DIARIZATION
    if (diarization_stream_state_) {
      diarization_stream_state_->InputFinished();
      return;
    }
#endif
    std::scoped_lock lock(mutex_);
    if (vad_stream_state_) {
      vad_stream_state_->InputFinished();
      return;
    }
    feat_extractor_.InputFinished();
  }

#if SHERPA_ONNX_ENABLE_SPEAKER_DIARIZATION
  void SetDiarizationStreamState(
      std::unique_ptr<DiarizationStreamState> state) {
    diarization_stream_state_ = std::move(state);
  }

  DiarizationStreamState *GetDiarizationStreamState() const {
    return diarization_stream_state_.get();
  }
#endif

  int32_t NumFramesReady() const {
    std::scoped_lock lock(mutex_);
    return feat_extractor_.NumFramesReady() - start_frame_index_;
  }

  bool IsLastFrame(int32_t frame) const {
    std::scoped_lock lock(mutex_);
    return feat_extractor_.IsLastFrame(frame + start_frame_index_);
  }

  std::vector<float> GetFrames(int32_t frame_index, int32_t n) const {
    std::scoped_lock lock(mutex_);
    return feat_extractor_.GetFrames(frame_index + start_frame_index_, n);
  }

  std::vector<float> GetBufferedFeatures(int32_t frame_index, int32_t n,
                                         bool is_final,
                                         int32_t *start_sample_offset) const {
    std::scoped_lock lock(mutex_);
    return feat_extractor_.GetBufferedFeatures(
        frame_index + start_frame_index_, n, is_final, start_sample_offset);
  }

  int32_t NumTrailingSamples() const {
    std::scoped_lock lock(mutex_);
    return feat_extractor_.NumTrailingSamples();
  }

  void Reset() {
    std::scoped_lock lock(mutex_);
    ResetFrameCounters();
  }

  int32_t &GetNumProcessedFrames() {
    std::scoped_lock lock(mutex_);
    return num_processed_frames_;
  }

  int32_t GetNumFramesSinceStart() const {
    std::scoped_lock lock(mutex_);
    return start_frame_index_;
  }

  int32_t &GetCurrentSegment() {
    std::scoped_lock lock(mutex_);
    return segment_;
  }

  void SetResult(const OnlineTransducerDecoderResult &r) { result_ = r; }

  OnlineTransducerDecoderResult &GetResult() { return result_; }

  void SetKeywordResult(const TransducerKeywordResult &r) {
    keyword_result_ = r;
  }
  TransducerKeywordResult &GetKeywordResult(bool remove_duplicates) {
    if (remove_duplicates) {
      if (!prev_keyword_result_.timestamps.empty() &&
          !keyword_result_.timestamps.empty() &&
          keyword_result_.timestamps[0] <=
              prev_keyword_result_.timestamps.back()) {
        return empty_keyword_result_;
      } else {
        prev_keyword_result_ = keyword_result_;
      }
      return keyword_result_;
    } else {
      return keyword_result_;
    }
  }

  OnlineCtcDecoderResult &GetCtcResult() { return ctc_result_; }

  void SetCtcResult(const OnlineCtcDecoderResult &r) { ctc_result_ = r; }

  void SetParaformerResult(const OnlineParaformerDecoderResult &r) {
    paraformer_result_ = r;
  }

  OnlineParaformerDecoderResult &GetParaformerResult() {
    return paraformer_result_;
  }

  OnlineParaformerDecoderResult CopyParaformerResult(
      int32_t *segment, int32_t *frames_since_start) const {
    std::scoped_lock lock(mutex_);
    *segment = segment_;
    *frames_since_start = start_frame_index_;
    return paraformer_result_;
  }

  void ResetParaformer() {
    std::scoped_lock lock(mutex_);
    if (!paraformer_result_.tokens.empty()) {
      ++segment_;
    }

    paraformer_result_ = {};
    states_.clear();
    paraformer_encoder_out_cache_.clear();
    paraformer_alpha_cache_.clear();

    // Keep the feature cache for the next overlapping chunk.
    ResetFrameCounters();
  }

  int32_t FeatureDim() const { return feat_extractor_.FeatureDim(); }

  void SetStates(std::vector<Ort::Value> states) {
    states_ = std::move(states);
  }

  std::vector<Ort::Value> &GetStates() { return states_; }

  void SetQnnStates(std::vector<OnlineStreamStateTensor> states) {
    qnn_states_ = std::move(states);
  }

  std::vector<OnlineStreamStateTensor> &GetQnnStates() { return qnn_states_; }

  void SetQnnResult(const OnlineTransducerDecoderResultNoOrt &r) {
    qnn_result_ = r;
  }

  OnlineTransducerDecoderResultNoOrt &GetQnnResult() { return qnn_result_; }

  void SetNeMoDecoderStates(std::vector<Ort::Value> decoder_states) {
    nemo_decoder_states_ = std::move(decoder_states);
  }

  void SetNeMoDecoderOut(Ort::Value decoder_out) {
    nemo_decoder_out_ = std::move(decoder_out);
  }

  std::vector<Ort::Value> &GetNeMoDecoderStates() {
    return nemo_decoder_states_;
  }

  Ort::Value &GetNeMoDecoderOut() { return nemo_decoder_out_; }

  const ContextGraphPtr &GetContextGraph() const { return context_graph_; }

  std::vector<float> &GetParaformerFeatCache() {
    return paraformer_feat_cache_;
  }

  std::vector<float> &GetParaformerEncoderOutCache() {
    return paraformer_encoder_out_cache_;
  }

  std::vector<float> &GetParaformerAlphaCache() {
    return paraformer_alpha_cache_;
  }

  void SetOption(const std::string &key, const std::string &value) {
    options_[key] = value;
  }

  bool HasOption(const std::string &key) const {
    return options_.count(key) != 0;
  }

  const std::string &GetOption(const std::string &key) const {
    auto it = options_.find(key);
    if (it != options_.end()) {
      return it->second;
    }
    static const std::string kEmpty;
    return kEmpty;
  }

  int32_t GetOptionInt(const std::string &key, int32_t default_value) const {
    auto it = options_.find(key);
    if (it != options_.end()) {
      return ToIntOrDefault(it->second, default_value);
    }
    return default_value;
  }

  float GetOptionFloat(const std::string &key, float default_value) const {
    auto it = options_.find(key);
    if (it != options_.end()) {
      return ToFloatOrDefault(it->second, default_value);
    }
    return default_value;
  }

  void SetFasterDecoder(std::unique_ptr<kaldi_decoder::FasterDecoder> decoder) {
    faster_decoder_ = std::move(decoder);
  }

  kaldi_decoder::FasterDecoder *GetFasterDecoder() const {
    return faster_decoder_.get();
  }

  int32_t &GetFasterDecoderProcessedFrames() {
    return faster_decoder_processed_frames_;
  }

  void SetKaldiStreamState(std::shared_ptr<KaldiStreamState> state) {
    kaldi_state_ = std::move(state);
  }

  std::shared_ptr<KaldiStreamState> GetKaldiStreamState() const {
    return kaldi_state_;
  }

 private:
  void ResetFrameCounters() {
    // We don't reset the feature extractor.
    start_frame_index_ += num_processed_frames_;
    num_processed_frames_ = 0;
  }

  FeatureExtractor feat_extractor_;
  mutable std::mutex mutex_;
  /// For contextual-biasing
  ContextGraphPtr context_graph_;
  int32_t num_processed_frames_ = 0;  // before subsampling
  int32_t start_frame_index_ = 0;     // never reset
  int32_t segment_ = 0;
  OnlineTransducerDecoderResult result_;
  TransducerKeywordResult prev_keyword_result_;
  TransducerKeywordResult keyword_result_;
  TransducerKeywordResult empty_keyword_result_;
  OnlineCtcDecoderResult ctc_result_;
  std::vector<Ort::Value> states_;  // states for transducer or ctc models
  std::vector<OnlineStreamStateTensor> qnn_states_;

  // states for nemo transducer models
  std::vector<Ort::Value> nemo_decoder_states_;

  // decoder out for nemo transducer models
  Ort::Value nemo_decoder_out_{nullptr};

  std::vector<float> paraformer_feat_cache_;
  std::vector<float> paraformer_encoder_out_cache_;
  std::vector<float> paraformer_alpha_cache_;
  OnlineParaformerDecoderResult paraformer_result_;
  OnlineTransducerDecoderResultNoOrt qnn_result_;
  std::unordered_map<std::string, std::string> options_;

  // set by VoiceActivityDetector::CreateStream()
  std::unique_ptr<VadStreamState> vad_stream_state_;
#if SHERPA_ONNX_ENABLE_SPEAKER_DIARIZATION
  std::unique_ptr<DiarizationStreamState> diarization_stream_state_;
#endif
  std::unique_ptr<kaldi_decoder::FasterDecoder> faster_decoder_;
  int32_t faster_decoder_processed_frames_ = 0;
  std::shared_ptr<KaldiStreamState> kaldi_state_;
};

OnlineStream::OnlineStream(const FeatureExtractorConfig &config /*= {}*/,
                           ContextGraphPtr context_graph /*= nullptr */)
    : impl_(std::make_unique<Impl>(config, std::move(context_graph))) {}

OnlineStream::~OnlineStream() = default;

void OnlineStream::AcceptWaveform(int32_t sampling_rate, const float *waveform,
                                  int32_t n) const {
  impl_->AcceptWaveform(sampling_rate, waveform, n);
}

void OnlineStream::InputFinished() const { impl_->InputFinished(); }

int32_t OnlineStream::NumFramesReady() const { return impl_->NumFramesReady(); }

bool OnlineStream::IsLastFrame(int32_t frame) const {
  return impl_->IsLastFrame(frame);
}

std::vector<float> OnlineStream::GetFrames(int32_t frame_index,
                                           int32_t n) const {
  return impl_->GetFrames(frame_index, n);
}

std::vector<float> OnlineStream::GetBufferedFeatures(
    int32_t frame_index, int32_t n, bool is_final,
    int32_t *start_sample_offset) const {
  return impl_->GetBufferedFeatures(frame_index, n, is_final,
                                    start_sample_offset);
}

int32_t OnlineStream::NumTrailingSamples() const {
  return impl_->NumTrailingSamples();
}

void OnlineStream::Reset() { impl_->Reset(); }

int32_t OnlineStream::FeatureDim() const { return impl_->FeatureDim(); }

int32_t &OnlineStream::GetNumProcessedFrames() {
  return impl_->GetNumProcessedFrames();
}

int32_t OnlineStream::GetNumFramesSinceStart() const {
  return impl_->GetNumFramesSinceStart();
}

int32_t &OnlineStream::GetCurrentSegment() {
  return impl_->GetCurrentSegment();
}

void OnlineStream::SetResult(const OnlineTransducerDecoderResult &r) {
  impl_->SetResult(r);
}

OnlineTransducerDecoderResult &OnlineStream::GetResult() {
  return impl_->GetResult();
}

void OnlineStream::SetKeywordResult(const TransducerKeywordResult &r) {
  impl_->SetKeywordResult(r);
}

TransducerKeywordResult &OnlineStream::GetKeywordResult(
    bool remove_duplicates /*=false*/) {
  return impl_->GetKeywordResult(remove_duplicates);
}

OnlineCtcDecoderResult &OnlineStream::GetCtcResult() {
  return impl_->GetCtcResult();
}

void OnlineStream::SetCtcResult(const OnlineCtcDecoderResult &r) {
  impl_->SetCtcResult(r);
}

void OnlineStream::SetParaformerResult(const OnlineParaformerDecoderResult &r) {
  impl_->SetParaformerResult(r);
}

OnlineParaformerDecoderResult &OnlineStream::GetParaformerResult() {
  return impl_->GetParaformerResult();
}

OnlineParaformerDecoderResult OnlineStream::CopyParaformerResult(
    int32_t *segment, int32_t *frames_since_start) const {
  return impl_->CopyParaformerResult(segment, frames_since_start);
}

void OnlineStream::ResetParaformer() { impl_->ResetParaformer(); }

void OnlineStream::SetStates(std::vector<Ort::Value> states) {
  impl_->SetStates(std::move(states));
}

std::vector<Ort::Value> &OnlineStream::GetStates() {
  return impl_->GetStates();
}

void OnlineStream::SetQnnStates(std::vector<OnlineStreamStateTensor> states) {
  impl_->SetQnnStates(std::move(states));
}

std::vector<OnlineStreamStateTensor> &OnlineStream::GetQnnStates() {
  return impl_->GetQnnStates();
}

void OnlineStream::SetQnnResult(const OnlineTransducerDecoderResultNoOrt &r) {
  impl_->SetQnnResult(r);
}

OnlineTransducerDecoderResultNoOrt &OnlineStream::GetQnnResult() {
  return impl_->GetQnnResult();
}

void OnlineStream::SetNeMoDecoderStates(
    std::vector<Ort::Value> decoder_states) {
  return impl_->SetNeMoDecoderStates(std::move(decoder_states));
}

void OnlineStream::SetNeMoDecoderOut(Ort::Value decoder_out) {
  return impl_->SetNeMoDecoderOut(std::move(decoder_out));
}

std::vector<Ort::Value> &OnlineStream::GetNeMoDecoderStates() {
  return impl_->GetNeMoDecoderStates();
}

Ort::Value &OnlineStream::GetNeMoDecoderOut() {
  return impl_->GetNeMoDecoderOut();
}

const ContextGraphPtr &OnlineStream::GetContextGraph() const {
  return impl_->GetContextGraph();
}

void OnlineStream::SetFasterDecoder(
    std::unique_ptr<kaldi_decoder::FasterDecoder> decoder) {
  impl_->SetFasterDecoder(std::move(decoder));
}

kaldi_decoder::FasterDecoder *OnlineStream::GetFasterDecoder() const {
  return impl_->GetFasterDecoder();
}

int32_t &OnlineStream::GetFasterDecoderProcessedFrames() {
  return impl_->GetFasterDecoderProcessedFrames();
}

void OnlineStream::SetKaldiStreamState(
    std::shared_ptr<KaldiStreamState> state) {
  impl_->SetKaldiStreamState(std::move(state));
}

std::shared_ptr<KaldiStreamState> OnlineStream::GetKaldiStreamState() const {
  return impl_->GetKaldiStreamState();
}

std::vector<float> &OnlineStream::GetParaformerFeatCache() {
  return impl_->GetParaformerFeatCache();
}

std::vector<float> &OnlineStream::GetParaformerEncoderOutCache() {
  return impl_->GetParaformerEncoderOutCache();
}

std::vector<float> &OnlineStream::GetParaformerAlphaCache() {
  return impl_->GetParaformerAlphaCache();
}

void OnlineStream::SetOption(const std::string &key, const std::string &value) {
  impl_->SetOption(key, value);
}

bool OnlineStream::HasOption(const std::string &key) const {
  return impl_->HasOption(key);
}

const std::string &OnlineStream::GetOption(const std::string &key) const {
  return impl_->GetOption(key);
}

int32_t OnlineStream::GetOptionInt(const std::string &key,
                                   int32_t default_value) const {
  return impl_->GetOptionInt(key, default_value);
}

float OnlineStream::GetOptionFloat(const std::string &key,
                                   float default_value) const {
  return impl_->GetOptionFloat(key, default_value);
}

void OnlineStream::SetVadStreamState(std::unique_ptr<VadStreamState> state) {
  impl_->SetVadStreamState(std::move(state));
}

VadStreamState *OnlineStream::GetVadStreamState() const {
  return impl_->GetVadStreamState();
}

#if SHERPA_ONNX_ENABLE_SPEAKER_DIARIZATION
void OnlineStream::SetDiarizationStreamState(
    std::unique_ptr<DiarizationStreamState> state) {
  impl_->SetDiarizationStreamState(std::move(state));
}

DiarizationStreamState *OnlineStream::GetDiarizationStreamState() const {
  return impl_->GetDiarizationStreamState();
}
#endif

}  // namespace sherpa_onnx
