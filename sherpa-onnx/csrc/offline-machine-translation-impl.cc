// sherpa-onnx/csrc/offline-machine-translation-impl.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-machine-translation-impl.h"

#include <memory>

#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/offline-machine-translation-voxnexus-impl.h"

#if __ANDROID_API__ >= 9
#include "android/asset_manager.h"
#endif

#if __OHOS__
#include "rawfile/raw_file_manager.h"
#endif

namespace sherpa_onnx {

std::unique_ptr<OfflineMachineTranslationImpl>
OfflineMachineTranslationImpl::Create(
    const OfflineMachineTranslationConfig &config) {
  if (!config.model_config.voxnexus.encoder.empty() ||
      !config.model_config.voxnexus.decoder.empty() ||
      !config.model_config.voxnexus.tokenizer.empty()) {
    return std::make_unique<OfflineMachineTranslationVoxNexusImpl>(config);
  }

  SHERPA_ONNX_LOGE("Please provide a model");
  SHERPA_ONNX_EXIT(-1);
  return nullptr;
}

template <typename Manager>
std::unique_ptr<OfflineMachineTranslationImpl>
OfflineMachineTranslationImpl::Create(
    Manager *mgr, const OfflineMachineTranslationConfig &config) {
  if (!config.model_config.voxnexus.encoder.empty() ||
      !config.model_config.voxnexus.decoder.empty() ||
      !config.model_config.voxnexus.tokenizer.empty()) {
    return std::make_unique<OfflineMachineTranslationVoxNexusImpl>(mgr, config);
  }

  SHERPA_ONNX_LOGE("Please provide a model");
  SHERPA_ONNX_EXIT(-1);
  return nullptr;
}

#if __ANDROID_API__ >= 9
template std::unique_ptr<OfflineMachineTranslationImpl>
OfflineMachineTranslationImpl::Create(
    AAssetManager *mgr, const OfflineMachineTranslationConfig &config);
#endif

#if __OHOS__
template std::unique_ptr<OfflineMachineTranslationImpl>
OfflineMachineTranslationImpl::Create(
    NativeResourceManager *mgr, const OfflineMachineTranslationConfig &config);
#endif

}  // namespace sherpa_onnx
