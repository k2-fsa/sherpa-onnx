// sherpa-onnx/csrc/forced-aligner-impl.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/forced-aligner-impl.h"

#include <memory>

#if __ANDROID_API__ >= 9
#include "android/asset_manager.h"
#include "android/asset_manager_jni.h"
#endif

#if __OHOS__
#include "rawfile/raw_file_manager.h"
#endif

#include "sherpa-onnx/csrc/forced-aligner-mfa-impl.h"

namespace sherpa_onnx {

std::unique_ptr<ForcedAlignerImpl> ForcedAlignerImpl::Create(
    const ForcedAlignerConfig &config) {
  return std::make_unique<ForcedAlignerMfaImpl>(config);
}

template <typename Manager>
std::unique_ptr<ForcedAlignerImpl> ForcedAlignerImpl::Create(
    Manager *mgr, const ForcedAlignerConfig &config) {
  return std::make_unique<ForcedAlignerMfaImpl>(mgr, config);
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
