// sherpa-onnx/csrc/offline-recognizer-funasr-nano-impl.h
//
// Copyright (c)  2025  zengyw

#ifndef SHERPA_ONNX_CSRC_OFFLINE_RECOGNIZER_FUNASR_NANO_IMPL_H_
#define SHERPA_ONNX_CSRC_OFFLINE_RECOGNIZER_FUNASR_NANO_IMPL_H_

#include <algorithm>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/funasr-nano-tokenizer.h"
#include "sherpa-onnx/csrc/offline-funasr-nano-model.h"
#include "sherpa-onnx/csrc/offline-model-config.h"
#include "sherpa-onnx/csrc/offline-recognizer-impl.h"
#include "sherpa-onnx/csrc/offline-recognizer.h"
#include "sherpa-onnx/csrc/pad-sequence.h"

namespace sherpa_onnx {

// Returns true when the (LFR-stacked) fbank frames are all identical, which
// for this model family means the clip is digital silence: dither is disabled
// and the fbank is deterministic, so constant samples produce constant frames
// while any real signal varies from frame to frame.
//
// Exposed here (rather than kept file-local) so it can be unit tested.
bool FunASRNanoAudioIsSilent(const float *features, int32_t n);

// Build the prompt with per-stream hotwords, language, itn, and user_prompt
// options. Missing options use config defaults; empty string options override
// them. For itn, 0 disables, nonzero integers enable, and invalid/empty values
// use the config default. Neither the stream nor the config is modified.
std::string FunASRNanoBuildUserPrompt(
    const OfflineFunASRNanoModelConfig &config, const OfflineStream &stream);

struct FunASRNanoContextPlan {
  // Audio placeholders to keep (>= 0), or -1 when the prompt scaffold alone
  // exceeds max_seq_len and callers must keep a suffix of source_ids.
  int32_t keep_audio = 0;
  // Number of suffix tokens to keep when keep_audio < 0.
  int32_t fallback_context_len = 0;
  bool truncated = false;
};

// Plan context truncation within max_seq_len so long clips leave room in the
// KV cache for decoding instead of filling max_seq_len with prompt+audio.
FunASRNanoContextPlan FunASRNanoPlanContextTruncation(int32_t before_len,
                                                      int32_t audio_token_len,
                                                      int32_t after_len,
                                                      int32_t max_seq_len,
                                                      int32_t max_new_tokens);

// Advance KV-cache step metadata (attention_mask, mask_len, cache_pos_start,
// and updated valid_len) for one prefill or single-token decode step.
// Returns false when the step would exceed max_seq_len.
bool FunASRNanoPrepareStep(bool is_first_step, int32_t context_len,
                           int32_t max_seq_len, int32_t *valid_len,
                           std::vector<int64_t> *attention_mask,
                           int32_t *mask_len, int32_t *cache_pos_start);

class OfflineRecognizerFunASRNanoImpl : public OfflineRecognizerImpl {
 public:
  explicit OfflineRecognizerFunASRNanoImpl(
      const OfflineRecognizerConfig &config);

  template <typename Manager>
  OfflineRecognizerFunASRNanoImpl(Manager *mgr,
                                  const OfflineRecognizerConfig &config);

  std::unique_ptr<OfflineStream> CreateStream() const override;

  void DecodeStreams(OfflineStream **ss, int32_t n) const override;

  OfflineRecognizerConfig GetConfig() const override { return config_; }

 private:
  void InitFeatConfig();
  std::vector<float> ApplyLFR(const std::vector<float> &in) const;

  std::vector<int64_t> BuildSourceIds(const std::string &system_prompt,
                                      const std::string &user_prompt,
                                      int32_t audio_token_len,
                                      int32_t &fbank_beg_idx,
                                      int32_t &fake_token_len) const;

  int64_t SampleTokenFromLogitsFp16OrFp32(const void *logits,
                                         bool is_fp16,
                                         int32_t vocab_size) const;

  int64_t SampleTokenWithTemperatureAndTopP(const void *logits,
                                            bool is_fp16,
                                            int32_t vocab_size,
                                            float temperature,
                                            float top_p) const;

  OfflineRecognitionResult GenerateText(Ort::Value encoder_out,
                                       const std::string &system_prompt,
                                       const std::string &user_prompt) const;

  OfflineRecognizerConfig config_;
  std::unique_ptr<OfflineFunASRNanoModel> model_;
  std::unique_ptr<FunASRNanoTokenizer> tokenizer_;
  mutable std::mt19937 rng_;
  // Protects rng_, which is shared and drawn from by
  // SampleTokenWithTemperatureAndTopP(). DecodeStreams() may be called
  // concurrently from multiple threads on the same recognizer instance (see
  // sherpa-onnx-offline-parallel.cc), so draws from rng_ must be serialized to
  // avoid a data race.
  mutable std::mutex rng_mutex_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_RECOGNIZER_FUNASR_NANO_IMPL_H_

