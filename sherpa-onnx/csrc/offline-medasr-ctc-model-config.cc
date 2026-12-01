// sherpa-onnx/csrc/offline-medasr-ctc-model-config.cc
//
// Copyright (c)  2025  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-medasr-ctc-model-config.h"

#include <sstream>
#include <string>

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"

namespace sherpa_onnx {

void OfflineMedAsrCtcModelConfig::Register(ParseOptions *po) {
  po->Register(
      "medasr", &model,
      "Path to model.onnx from MedASR. Please see "
      "https://github.com/k2-fsa/sherpa-onnx/pull/2934 for available models");
}

// 'exists' resolves a path either against the file system or against a
// resource manager.
template <typename Exists>
static bool ValidateOfflineMedAsrCtcModelConfig(
    const OfflineMedAsrCtcModelConfig &config, const Exists &exists) {
  if (!exists(config.model)) {
    SHERPA_ONNX_LOGE("MedASR model: '%s' does not exist", config.model.c_str());
    return false;
  }

  return true;
}

bool OfflineMedAsrCtcModelConfig::Validate() const {
  return ValidateOfflineMedAsrCtcModelConfig(
      *this, [](const std::string &p) -> bool { return FileExists(p); });
}

template <typename Manager>
bool OfflineMedAsrCtcModelConfig::Validate(Manager *mgr) const {
  return ValidateOfflineMedAsrCtcModelConfig(
      *this,
      [mgr](const std::string &p) -> bool { return FileExists(mgr, p); });
}

#if __ANDROID_API__ >= 9
template bool OfflineMedAsrCtcModelConfig::Validate(AAssetManager *mgr) const;
#endif

#if __OHOS__
template bool OfflineMedAsrCtcModelConfig::Validate(
    NativeResourceManager *mgr) const;
#endif

std::string OfflineMedAsrCtcModelConfig::ToString() const {
  std::ostringstream os;

  os << "OfflineMedAsrCtcModelConfig(";
  os << "model=\"" << model << "\")";

  return os.str();
}

}  // namespace sherpa_onnx
