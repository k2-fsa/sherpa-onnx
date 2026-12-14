// sherpa-onnx/csrc/offline-funasr-nano-model-config.cc
//
// Copyright (c)  2025  zengyw

#include "sherpa-onnx/csrc/offline-funasr-nano-model-config.h"

#include <sstream>
#include <string>

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"

namespace sherpa_onnx {

void OfflineFunASRNanoModelConfig::Register(ParseOptions *po) {
  po->Register("funasr-nano-encoder-adaptor", &encoder_adaptor,
               "Path to encoder_adaptor.onnx for FunASR-nano");

  po->Register("funasr-nano-llm", &llm,
               "Path to llm.onnx for FunASR-nano (KV cache mode)");

  po->Register("funasr-nano-embedding", &embedding,
               "Path to embedding.onnx for FunASR-nano");

  po->Register(
      "funasr-nano-tokenizer", &tokenizer,
      "Path to tokenizer directory (e.g., Qwen3-0.6B) for FunASR-nano");

  po->Register("funasr-nano-system-prompt", &system_prompt,
               "System prompt for FunASR-nano");

  po->Register("funasr-nano-user-prompt", &user_prompt,
               "User prompt template for FunASR-nano");

  po->Register("funasr-nano-max-new-tokens", &max_new_tokens,
               "Maximum number of new tokens to generate for FunASR-nano");

  po->Register("funasr-nano-temperature", &temperature,
               "Sampling temperature for FunASR-nano");

  po->Register("funasr-nano-top-p", &top_p,
               "Top-p (nucleus) sampling threshold for FunASR-nano");

  po->Register("funasr-nano-seed", &seed, "Random seed for FunASR-nano");

  po->Register("funasr-nano-language", &language,
               "Language for transcription (empty string means None)");

  po->Register("funasr-nano-itn", &itn,
               "Whether to apply inverse text normalization (default: true)");

  po->Register("funasr-nano-hotwords", &hotwords,
               "Hotwords (comma-separated, e.g., \"Sherpa,FunASR\")");
}

// 'exists' resolves a path either against the file system or against a
// resource manager.
template <typename Exists>
static bool ValidateOfflineFunASRNanoModelConfig(
    const OfflineFunASRNanoModelConfig &config, const Exists &exists) {
  if (config.encoder_adaptor.empty()) {
    SHERPA_ONNX_LOGE("--funasr-nano-encoder-adaptor is required");
    return false;
  }

  if (!exists(config.encoder_adaptor)) {
    SHERPA_ONNX_LOGE("--funasr-nano-encoder-adaptor: '%s' does not exist",
                     config.encoder_adaptor.c_str());
    return false;
  }

  if (config.llm.empty()) {
    SHERPA_ONNX_LOGE("--funasr-nano-llm is required");
    return false;
  }

  if (!exists(config.llm)) {
    SHERPA_ONNX_LOGE("--funasr-nano-llm: '%s' does not exist",
                     config.llm.c_str());
    return false;
  }

  if (config.tokenizer.empty()) {
    SHERPA_ONNX_LOGE("--funasr-nano-tokenizer is required");
    return false;
  }

  if (!exists(config.tokenizer + "/vocab.json")) {
    SHERPA_ONNX_LOGE(
        "'%s/vocab.json' does not exist. Please check --funasr-nano-tokenizer",
        config.tokenizer.c_str());
    return false;
  }

  if (!exists(config.tokenizer + "/merges.txt")) {
    SHERPA_ONNX_LOGE(
        "'%s/merges.txt' does not exist. Please check --funasr-nano-tokenizer",
        config.tokenizer.c_str());
    return false;
  }

  if (!exists(config.tokenizer + "/tokenizer.json")) {
    SHERPA_ONNX_LOGE(
        "'%s/tokenizer.json' does not exist. Please check "
        "--funasr-nano-tokenizer",
        config.tokenizer.c_str());
    return false;
  }

  if (config.embedding.empty()) {
    SHERPA_ONNX_LOGE("--funasr-nano-embedding is required");
    return false;
  }

  if (!exists(config.embedding)) {
    SHERPA_ONNX_LOGE("--funasr-nano-embedding: '%s' does not exist",
                     config.embedding.c_str());
    return false;
  }

  if (config.max_new_tokens <= 0) {
    SHERPA_ONNX_LOGE("--funasr-nano-max-new-tokens should be > 0. Given: %d",
                     config.max_new_tokens);
    return false;
  }

  if (config.temperature < 0.0f) {
    SHERPA_ONNX_LOGE("--funasr-nano-temperature should be >= 0.0. Given: %f",
                     config.temperature);
    return false;
  }

  if (config.top_p < 0.0f || config.top_p > 1.0f) {
    SHERPA_ONNX_LOGE("--funasr-nano-top-p should be in [0.0, 1.0]. Given: %f",
                     config.top_p);
    return false;
  }

  return true;
}

bool OfflineFunASRNanoModelConfig::Validate() const {
  return ValidateOfflineFunASRNanoModelConfig(
      *this, [](const std::string &p) -> bool { return FileExists(p); });
}

template <typename Manager>
bool OfflineFunASRNanoModelConfig::Validate(Manager *mgr) const {
  return ValidateOfflineFunASRNanoModelConfig(
      *this,
      [mgr](const std::string &p) -> bool { return FileExists(mgr, p); });
}

#if __ANDROID_API__ >= 9
template bool OfflineFunASRNanoModelConfig::Validate(AAssetManager *mgr) const;
#endif

#if __OHOS__
template bool OfflineFunASRNanoModelConfig::Validate(
    NativeResourceManager *mgr) const;
#endif

std::string OfflineFunASRNanoModelConfig::ToString() const {
  std::ostringstream os;

  os << "OfflineFunASRNanoModelConfig(";
  os << "encoder_adaptor=\"" << encoder_adaptor << "\", ";
  os << "llm=\"" << llm << "\", ";
  os << "embedding=\"" << embedding << "\", ";
  os << "tokenizer=\"" << tokenizer << "\", ";
  os << "system_prompt=\"" << system_prompt << "\", ";
  os << "user_prompt=\"" << user_prompt << "\", ";
  os << "max_new_tokens=" << max_new_tokens << ", ";
  os << "temperature=" << temperature << ", ";
  os << "top_p=" << top_p << ", ";
  os << "seed=" << seed << ", ";
  os << "language=\"" << language << "\", ";
  os << "itn=" << (itn ? "True" : "False") << ", ";
  os << "hotwords=\"" << hotwords << "\")";

  return os.str();
}

}  // namespace sherpa_onnx
