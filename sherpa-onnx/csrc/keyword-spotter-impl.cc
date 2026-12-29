// sherpa-onnx/csrc/keyword-spotter-impl.cc
//
// Copyright (c)  2023-2024  Xiaomi Corporation

#include "sherpa-onnx/csrc/keyword-spotter-impl.h"

#include <memory>
#include <stdexcept>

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

std::unique_ptr<KeywordSpotterImpl> KeywordSpotterImpl::Create(
    const KeywordSpotterConfig &config) {
  if (config.model_config.transducer.encoder.empty() ||
      !config.Validate()) {
    throw std::invalid_argument("Invalid keyword spotter configuration");
  }
#if SHERPA_ONNX_ENABLE_RKNN
  if (config.model_config.provider_config.provider == "rknn") {
    return std::make_unique<KeywordSpotterTransducerRknnImpl>(config);
  }
#else
  if (config.model_config.provider_config.provider == "rknn") {
    throw std::invalid_argument("RKNN support is disabled");
  }
#endif
  return std::make_unique<KeywordSpotterTransducerImpl>(config);
}

template <typename Manager>
std::unique_ptr<KeywordSpotterImpl> KeywordSpotterImpl::Create(
    Manager *mgr, const KeywordSpotterConfig &config) {
  if (config.model_config.transducer.encoder.empty() ||
      !config.Validate(mgr)) {
    throw std::invalid_argument("Invalid keyword spotter configuration");
  }
#if SHERPA_ONNX_ENABLE_RKNN
  if (config.model_config.provider_config.provider == "rknn") {
    return std::make_unique<KeywordSpotterTransducerRknnImpl>(mgr, config);
  }
#else
  if (config.model_config.provider_config.provider == "rknn") {
    throw std::invalid_argument("RKNN support is disabled");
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
