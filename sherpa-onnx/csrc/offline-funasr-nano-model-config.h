// sherpa-onnx/csrc/offline-funasr-nano-model-config.h
//
// Copyright (c)  2025  zengyw

#ifndef SHERPA_ONNX_CSRC_OFFLINE_FUNASR_NANO_MODEL_CONFIG_H_
#define SHERPA_ONNX_CSRC_OFFLINE_FUNASR_NANO_MODEL_CONFIG_H_

#include <string>

#include "sherpa-onnx/csrc/parse-options.h"

namespace sherpa_onnx {

struct OfflineFunASRNanoModelConfig {
  // Path to encoder_adaptor.onnx
  std::string encoder_adaptor;

  // Path to llm.onnx (KV cache model)
  std::string llm;

  // Path to embedding.onnx
  std::string embedding;

  // Path to tokenizer directory (e.g., Qwen3-0.6B)
  std::string tokenizer;

  // System prompt
  std::string system_prompt = "You are a helpful assistant.";

  // User prompt template (will be filled with audio tokens)
  std::string user_prompt = "语音转写：";

  // Maximum number of new tokens to generate
  int32_t max_new_tokens = 512;

  // Sampling temperature
  float temperature = 1e-6f;

  // Top-p (nucleus) sampling threshold
  float top_p = 0.8f;

  // Random seed for reproducibility
  int32_t seed = 42;

  // Language for transcription (empty string means None)
  std::string language;

  // Whether to apply inverse text normalization (ITN)
  bool itn = true;

  // Hotwords
  std::string hotwords;

  OfflineFunASRNanoModelConfig() = default;

  void Register(ParseOptions *po);
  bool Validate() const;

  // Like Validate(), for files given by a resource manager (Android asset
  // manager / OHOS native resource manager): paths are relative to the
  // resource root.
  template <typename Manager>
  bool Validate(Manager *mgr) const;

  std::string ToString() const;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_FUNASR_NANO_MODEL_CONFIG_H_

