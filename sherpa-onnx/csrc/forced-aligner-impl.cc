// sherpa-onnx/csrc/forced-aligner-impl.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/forced-aligner-impl.h"

#include <memory>
#include <stdexcept>

#if __ANDROID_API__ >= 9
#include "android/asset_manager.h"
#include "android/asset_manager_jni.h"
#endif

#if __OHOS__
#include "rawfile/raw_file_manager.h"
#endif

#include "sherpa-onnx/csrc/forced-aligner-ciada-impl.h"
#include "sherpa-onnx/csrc/forced-aligner-mfa-impl.h"

namespace sherpa_onnx {

std::unique_ptr<ForcedAlignerImpl> ForcedAlignerImpl::Create(
    const ForcedAlignerConfig &config) {
  if (config.model_type.empty() || config.model_type == "mfa") {
    return std::make_unique<ForcedAlignerMfaImpl>(config);
  }
  if (config.model_type == "ciada") {
    return std::make_unique<ForcedAlignerCiadaImpl>(config);
  }
  throw std::invalid_argument("ForcedAligner: unsupported model_type '" +
                              config.model_type + "'. Expect mfa or ciada");
}

template <typename Manager>
std::unique_ptr<ForcedAlignerImpl> ForcedAlignerImpl::Create(
    Manager *mgr, const ForcedAlignerConfig &config) {
  if (config.model_type.empty() || config.model_type == "mfa") {
    return std::make_unique<ForcedAlignerMfaImpl>(mgr, config);
  }
  if (config.model_type == "ciada") {
    return std::make_unique<ForcedAlignerCiadaImpl>(mgr, config);
  }
  throw std::invalid_argument("ForcedAligner: unsupported model_type '" +
                              config.model_type + "'. Expect mfa or ciada");
}

#if __ANDROID_API__ >= 9
template std::unique_ptr<ForcedAlignerImpl> ForcedAlignerImpl::Create(
    AAssetManager *mgr, const ForcedAlignerConfig &config);
#endif

#if __OHOS__
template std::unique_ptr<ForcedAlignerImpl> ForcedAlignerImpl::Create(
    NativeResourceManager *mgr, const ForcedAlignerConfig &config);
#endif

}  // namespace sherpa_onnx
