// sherpa-onnx/csrc/offline-recognizer-qwen3-asr-impl.h
//
// Copyright (c)  2026   zengyw

#ifndef SHERPA_ONNX_CSRC_OFFLINE_RECOGNIZER_QWEN3_ASR_IMPL_H_
#define SHERPA_ONNX_CSRC_OFFLINE_RECOGNIZER_QWEN3_ASR_IMPL_H_

#include <cstdint>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/offline-model-config.h"
#include "sherpa-onnx/csrc/offline-qwen3-asr-model.h"
#include "sherpa-onnx/csrc/offline-recognizer-impl.h"
#include "sherpa-onnx/csrc/offline-recognizer.h"
#include "sherpa-onnx/csrc/qwen-asr-tokenizer.h"

namespace sherpa_onnx {

// Trims trailing near-silent frames from audio_features (shape [1, A, H]).
// If every frame's energy stays below the silence threshold, the tensor is
// returned unmodified and, when |all_silent| is not null, |*all_silent| is
// set to true so the caller can treat the clip as having no speech content.
// Exposed here (rather than kept file-local) so it can be unit tested.
Ort::Value TrimAudioFeatures(Ort::Value audio_features, OrtAllocator *allocator,
                             bool *all_silent = nullptr);

// Builds the system-role content for Qwen3-ASR prompts. When the model
// tokenizer defines Reson8 control tokens (e.g. Rumble-2-Flash), prepends
// |default_control_tokens| unless |hotwords| already carries <digits> or
// <nodigits>.
std::string BuildQwen3SystemPromptText(
    const std::string &hotwords, const std::string &default_control_tokens);

// Plans how many audio placeholders to retain within |max_seq_len| so long
// clips reserve KV cache slots for decoding instead of filling |max_seq_len|
// completely. Returns < 0 when the prompt scaffold alone exceeds |max_seq_len|,
// 0 when no audio token fits, or the number of audio tokens to keep.
int32_t Qwen3PlanAudioTruncation(int32_t before_len, int32_t audio_token_len,
                                 int32_t one_audio_len, int32_t after_len,
                                 int32_t max_seq_len, int32_t max_new_tokens);

// Samples a token from FP16 or FP32 logits with temperature and nucleus
// (top-p) filtering. Exposed here so it can be unit tested and benchmarked.
int64_t Qwen3SampleTokenWithTemperatureAndTopP(
    const void *logits, bool is_fp16, int32_t vocab_size, float temperature,
    float top_p, std::mt19937 *rng, std::mutex *rng_mutex,
    int64_t avoid_id = -1);

class OfflineRecognizerQwen3ASRImpl : public OfflineRecognizerImpl {
 public:
  explicit OfflineRecognizerQwen3ASRImpl(const OfflineRecognizerConfig &config);

  template <typename Manager>
  OfflineRecognizerQwen3ASRImpl(Manager *mgr,
                                const OfflineRecognizerConfig &config);

  std::unique_ptr<OfflineStream> CreateStream() const override;

  void DecodeStreams(OfflineStream **ss, int32_t n) const override;

  OfflineRecognizerConfig GetConfig() const override { return config_; }

 private:
  void InitPromptTemplateIds();
  std::vector<int64_t> BuildSourceIds(const std::string &hotwords,
                                      const std::string &language,
                                      int32_t audio_token_len,
                                      int32_t *before_len,
                                      int32_t *fake_audio_token_len) const;

  int64_t SampleTokenFromLogitsFp16OrFp32(const void *logits, bool is_fp16,
                                          int32_t vocab_size) const;
  int64_t SampleTokenFromLogits(const Ort::Value &logits, int32_t time_index,
                                float temperature, float top_p) const;

  int64_t SampleTokenWithTemperatureAndTopP(const void *logits, bool is_fp16,
                                            int32_t vocab_size,
                                            float temperature, float top_p,
                                            int64_t avoid_id = -1) const;

  OfflineRecognitionResult GenerateText(Ort::Value audio_features,
                                        int32_t audio_token_len,
                                        OfflineStream *stream) const;

  void Decode(OfflineStream *stream) const;

  OfflineRecognizerConfig config_;
  std::unique_ptr<OfflineQwen3ASRModel> model_;
  std::unique_ptr<QwenAsrTokenizer> tokenizer_;
  std::vector<int64_t> audio_pad_ids_;
  std::vector<int64_t> prompt_ids_after_;
  std::string default_system_control_tokens_;
  int64_t asr_text_token_id_ = -1;
  mutable std::mt19937 rng_;
  // Protects rng_, which is shared and drawn from by
  // SampleTokenWithTemperatureAndTopP(). DecodeStreams() may be called
  // concurrently from multiple threads on the same recognizer instance (see
  // sherpa-onnx-offline-parallel.cc), so draws from rng_ must be serialized to
  // avoid a data race.
  mutable std::mutex rng_mutex_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_RECOGNIZER_QWEN3_ASR_IMPL_H_
