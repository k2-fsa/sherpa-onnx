// sherpa-onnx/csrc/offline-qwen3-asr-model-config.cc
//
// Copyright (c)  2026  zengyw

#include "sherpa-onnx/csrc/offline-qwen3-asr-model-config.h"

#include <sstream>
#include <string>

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"

namespace sherpa_onnx {

void OfflineQwen3ASRModelConfig::Register(ParseOptions *po) {
  po->Register("qwen3-asr-conv-frontend", &conv_frontend,
               "Path to conv_frontend model (.onnx or .ort) for Qwen3-ASR");

  po->Register("qwen3-asr-encoder", &encoder,
               "Path to encoder model (.onnx or .ort) for Qwen3-ASR");

  po->Register("qwen3-asr-decoder", &decoder,
               "Path to decoder model (.onnx or .ort) for Qwen3-ASR (KV cache mode)");

  po->Register(
      "qwen3-asr-tokenizer", &tokenizer,
      "Path to tokenizer directory (e.g., Qwen3-ASR-0.6B) for Qwen3-ASR");

  po->Register("qwen3-asr-hotwords", &hotwords,
               "Optional comma-separated hotwords (UTF-8, ASCII ','), e.g. "
               "\"foo,bar,baz\".");

  po->Register("qwen3-asr-max-total-len", &max_total_len,
               "Maximum total sequence length for Qwen3-ASR");

  po->Register("qwen3-asr-max-new-tokens", &max_new_tokens,
               "Maximum number of new tokens to generate for Qwen3-ASR");

  po->Register("qwen3-asr-temperature", &temperature,
               "Sampling temperature for Qwen3-ASR");

  po->Register("qwen3-asr-top-p", &top_p,
               "Top-p (nucleus) sampling threshold for Qwen3-ASR");

  po->Register("qwen3-asr-seed", &seed, "Random seed for Qwen3-ASR");
}

// 'exists' resolves a path either against the file system or against a
// resource manager.
template <typename Exists>
static bool ValidateOfflineQwen3ASRModelConfig(
    const OfflineQwen3ASRModelConfig &config, const Exists &exists) {
  if (config.conv_frontend.empty()) {
    SHERPA_ONNX_LOGE("--qwen3-asr-conv-frontend is required");
    return false;
  }

  if (!exists(config.conv_frontend)) {
    SHERPA_ONNX_LOGE("--qwen3-asr-conv-frontend: '%s' does not exist",
                     config.conv_frontend.c_str());
    return false;
  }

  if (config.encoder.empty()) {
    SHERPA_ONNX_LOGE("--qwen3-asr-encoder is required");
    return false;
  }

  if (!exists(config.encoder)) {
    SHERPA_ONNX_LOGE("--qwen3-asr-encoder: '%s' does not exist",
                     config.encoder.c_str());
    return false;
  }

  if (config.decoder.empty()) {
    SHERPA_ONNX_LOGE("--qwen3-asr-decoder is required");
    return false;
  }

  if (!exists(config.decoder)) {
    SHERPA_ONNX_LOGE("--qwen3-asr-decoder: '%s' does not exist",
                     config.decoder.c_str());
    return false;
  }

  if (config.tokenizer.empty()) {
    SHERPA_ONNX_LOGE("--qwen3-asr-tokenizer is required");
    return false;
  }

  if (!exists(config.tokenizer + "/vocab.json")) {
    SHERPA_ONNX_LOGE(
        "'%s/vocab.json' does not exist. Please check --qwen3-asr-tokenizer",
        config.tokenizer.c_str());
    return false;
  }

  if (!exists(config.tokenizer + "/merges.txt")) {
    SHERPA_ONNX_LOGE(
        "'%s/merges.txt' does not exist. Please check --qwen3-asr-tokenizer",
        config.tokenizer.c_str());
    return false;
  }

  if (!exists(config.tokenizer + "/tokenizer_config.json")) {
    SHERPA_ONNX_LOGE(
        "'%s/tokenizer_config.json' does not exist. Please check "
        "--qwen3-asr-tokenizer",
        config.tokenizer.c_str());
    return false;
  }

  if (config.max_total_len <= 0) {
    SHERPA_ONNX_LOGE("--qwen3-asr-max-total-len should be > 0. Given: %d",
                     config.max_total_len);
    return false;
  }

  if (config.max_new_tokens <= 0) {
    SHERPA_ONNX_LOGE("--qwen3-asr-max-new-tokens should be > 0. Given: %d",
                     config.max_new_tokens);
    return false;
  }

  if (config.temperature < 0.0f) {
    SHERPA_ONNX_LOGE("--qwen3-asr-temperature should be >= 0.0. Given: %f",
                     config.temperature);
    return false;
  }

  if (config.top_p < 0.0f || config.top_p > 1.0f) {
    SHERPA_ONNX_LOGE("--qwen3-asr-top-p should be in [0.0, 1.0]. Given: %f",
                     config.top_p);
    return false;
  }

  return true;
}

bool OfflineQwen3ASRModelConfig::Validate() const {
  return ValidateOfflineQwen3ASRModelConfig(
      *this, [](const std::string &p) -> bool { return FileExists(p); });
}

template <typename Manager>
bool OfflineQwen3ASRModelConfig::Validate(Manager *mgr) const {
  return ValidateOfflineQwen3ASRModelConfig(
      *this,
      [mgr](const std::string &p) -> bool { return FileExists(mgr, p); });
}

#if __ANDROID_API__ >= 9
template bool OfflineQwen3ASRModelConfig::Validate(AAssetManager *mgr) const;
#endif

#if __OHOS__
template bool OfflineQwen3ASRModelConfig::Validate(
    NativeResourceManager *mgr) const;
#endif

std::string OfflineQwen3ASRModelConfig::ToString() const {
  std::ostringstream os;

  os << "OfflineQwen3ASRModelConfig(";
  os << "conv_frontend=\"" << conv_frontend << "\", ";
  os << "encoder=\"" << encoder << "\", ";
  os << "decoder=\"" << decoder << "\", ";
  os << "tokenizer=\"" << tokenizer << "\", ";
  os << "hotwords=\"" << hotwords << "\", ";
  os << "max_total_len=" << max_total_len << ", ";
  os << "max_new_tokens=" << max_new_tokens << ", ";
  os << "temperature=" << temperature << ", ";
  os << "top_p=" << top_p << ", ";
  os << "seed=" << seed << ")";

  return os.str();
}

}  // namespace sherpa_onnx
