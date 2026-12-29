// sherpa-onnx/csrc/offline-source-separation-uvr-model-config.cc
//
// Copyright (c)  2025  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-source-separation-uvr-model-config.h"

#include <string>

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"

namespace sherpa_onnx {

void OfflineSourceSeparationUvrModelConfig::Register(ParseOptions *po) {
  po->Register("uvr-model", &model, "Path to the UVR model");
}

// 'exists' resolves a path either against the file system or against a
// resource manager.
template <typename Exists>
static bool ValidateUvrModelConfig(
    const OfflineSourceSeparationUvrModelConfig &config,
    const Exists &exists) {
  if (config.model.empty()) {
    SHERPA_ONNX_LOGE("Please provide --uvr-model");
    return false;
  }

  if (!exists(config.model)) {
    SHERPA_ONNX_LOGE("UVR model '%s' does not exist. ", config.model.c_str());
    return false;
  }

  return true;
}

bool OfflineSourceSeparationUvrModelConfig::Validate() const {
  return ValidateUvrModelConfig(
      *this, [](const std::string &p) -> bool { return FileExists(p); });
}

template <typename Manager>
bool OfflineSourceSeparationUvrModelConfig::Validate(Manager *mgr) const {
  return ValidateUvrModelConfig(*this, [mgr](const std::string &p) -> bool {
    return FileExists(mgr, p);
  });
}

#if __ANDROID_API__ >= 9
template bool OfflineSourceSeparationUvrModelConfig::Validate(
    AAssetManager *mgr) const;
#endif

#if __OHOS__
template bool OfflineSourceSeparationUvrModelConfig::Validate(
    NativeResourceManager *mgr) const;
#endif

std::string OfflineSourceSeparationUvrModelConfig::ToString() const {
  std::ostringstream os;

  os << "OfflineSourceSeparationUvrModelConfig(";
  os << "model=\"" << model << "\")";

  return os.str();
}

}  // namespace sherpa_onnx
