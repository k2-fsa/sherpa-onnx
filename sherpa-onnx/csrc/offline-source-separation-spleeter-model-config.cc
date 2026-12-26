// sherpa-onnx/csrc/offline-source-separation-spleeter-model-config.cc
//
// Copyright (c)  2025  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-source-separation-spleeter-model-config.h"

#include <string>

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"

namespace sherpa_onnx {

void OfflineSourceSeparationSpleeterModelConfig::Register(ParseOptions *po) {
  po->Register("spleeter-vocals", &vocals, "Path to the spleeter vocals model");

  po->Register("spleeter-accompaniment", &accompaniment,
               "Path to the spleeter accompaniment model");
}

// 'exists' resolves a path either against the file system or against a
// resource manager.
template <typename Exists>
static bool ValidateSpleeterModelConfig(
    const OfflineSourceSeparationSpleeterModelConfig &config,
    const Exists &exists) {
  if (config.vocals.empty()) {
    SHERPA_ONNX_LOGE("Please provide --spleeter-vocals");
    return false;
  }

  if (!exists(config.vocals)) {
    SHERPA_ONNX_LOGE("spleeter vocals '%s' does not exist. ",
                     config.vocals.c_str());
    return false;
  }

  if (config.accompaniment.empty()) {
    SHERPA_ONNX_LOGE("Please provide --spleeter-accompaniment");
    return false;
  }

  if (!exists(config.accompaniment)) {
    SHERPA_ONNX_LOGE("spleeter accompaniment '%s' does not exist. ",
                     config.accompaniment.c_str());
    return false;
  }

  return true;
}

bool OfflineSourceSeparationSpleeterModelConfig::Validate() const {
  return ValidateSpleeterModelConfig(
      *this, [](const std::string &p) -> bool { return FileExists(p); });
}

template <typename Manager>
bool OfflineSourceSeparationSpleeterModelConfig::Validate(Manager *mgr) const {
  return ValidateSpleeterModelConfig(
      *this,
      [mgr](const std::string &p) -> bool { return FileExists(mgr, p); });
}

#if __ANDROID_API__ >= 9
template bool OfflineSourceSeparationSpleeterModelConfig::Validate(
    AAssetManager *mgr) const;
#endif

#if __OHOS__
template bool OfflineSourceSeparationSpleeterModelConfig::Validate(
    NativeResourceManager *mgr) const;
#endif

std::string OfflineSourceSeparationSpleeterModelConfig::ToString() const {
  std::ostringstream os;

  os << "OfflineSourceSeparationSpleeterModelConfig(";
  os << "vocals=\"" << vocals << "\", ";
  os << "accompaniment=\"" << accompaniment << "\")";

  return os.str();
}

}  // namespace sherpa_onnx
