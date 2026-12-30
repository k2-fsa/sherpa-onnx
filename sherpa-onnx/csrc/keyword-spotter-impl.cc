// sherpa-onnx/csrc/keyword-spotter-impl.cc
//
// Copyright (c)  2023-2024  Xiaomi Corporation

#include "sherpa-onnx/csrc/keyword-spotter-impl.h"

#include <memory>
#include <stdexcept>
#include <string>

#if __ANDROID_API__ >= 9
#include "android/asset_manager.h"
#include "android/asset_manager_jni.h"
#endif

#if __OHOS__
#include "rawfile/raw_file_manager.h"
#endif

#include "sherpa-onnx/csrc/keyword-spotter-transducer-impl.h"
#include "sherpa-onnx/csrc/macros.h"

#if SHERPA_ONNX_ENABLE_RKNN
#include "sherpa-onnx/csrc/rknn/keyword-spotter-transducer-rknn-impl.h"
#endif

namespace sherpa_onnx {

void KeywordSpotterImpl::ValidateModelDimensions(int32_t context_size,
                                                 int32_t vocab_size,
                                                 int32_t chunk_size,
                                                 int32_t chunk_shift) {
  if (context_size <= 0) {
    throw std::invalid_argument("Expected context_size > 0, got " +
                                std::to_string(context_size));
  }
  if (vocab_size <= 0) {
    throw std::invalid_argument("Expected vocab_size > 0, got " +
                                std::to_string(vocab_size));
  }
  if (chunk_size <= 0 || chunk_shift <= 0 || chunk_shift > chunk_size) {
    throw std::invalid_argument("Expected 0 < decode_chunk_len <= T, got "
                                "decode_chunk_len=" +
                                std::to_string(chunk_shift) +
                                ", T=" + std::to_string(chunk_size));
  }
}

std::unique_ptr<KeywordSpotterImpl> KeywordSpotterImpl::Create(
    const KeywordSpotterConfig &config) {
  if (!config.Validate()) {
    throw std::invalid_argument("Invalid keyword spotter configuration");
  }
#if SHERPA_ONNX_ENABLE_RKNN
  if (config.model_config.provider_config.provider == "rknn") {
    return std::make_unique<KeywordSpotterTransducerRknnImpl>(config);
  }
#endif
  return std::make_unique<KeywordSpotterTransducerImpl>(config);
}

template <typename Manager>
std::unique_ptr<KeywordSpotterImpl> KeywordSpotterImpl::Create(
    Manager *mgr, const KeywordSpotterConfig &config) {
  if (!config.Validate(mgr)) {
    throw std::invalid_argument("Invalid keyword spotter configuration");
  }
#if SHERPA_ONNX_ENABLE_RKNN
  if (config.model_config.provider_config.provider == "rknn") {
    return std::make_unique<KeywordSpotterTransducerRknnImpl>(mgr, config);
  }
#endif
  return std::make_unique<KeywordSpotterTransducerImpl>(mgr, config);
}

#if __ANDROID_API__ >= 9
template std::unique_ptr<KeywordSpotterImpl> KeywordSpotterImpl::Create(
    AAssetManager *mgr, const KeywordSpotterConfig &config);
#endif

#if __OHOS__
template std::unique_ptr<KeywordSpotterImpl> KeywordSpotterImpl::Create(
    NativeResourceManager *mgr, const KeywordSpotterConfig &config);
#endif

}  // namespace sherpa_onnx
