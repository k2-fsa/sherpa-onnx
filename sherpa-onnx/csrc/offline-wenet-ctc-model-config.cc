// sherpa-onnx/csrc/offline-wenet-ctc-model-config.cc
//
// Copyright (c)  2023  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-wenet-ctc-model-config.h"

#include <string>

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"

namespace sherpa_onnx {

void OfflineWenetCtcModelConfig::Register(ParseOptions *po) {
  po->Register(
      "wenet-ctc-model", &model,
      "Path to model.onnx from WeNet. Please see "
      "https://github.com/k2-fsa/sherpa-onnx/pull/425 for available models");
}

// 'exists' resolves a path either against the file system or against a
// resource manager.
template <typename Exists>
static bool ValidateOfflineWenetCtcModelConfig(
    const OfflineWenetCtcModelConfig &config, const Exists &exists) {
  if (!exists(config.model)) {
    SHERPA_ONNX_LOGE("WeNet model: '%s' does not exist", config.model.c_str());
    return false;
  }

  return true;
}

bool OfflineWenetCtcModelConfig::Validate() const {
  return ValidateOfflineWenetCtcModelConfig(
      *this, [](const std::string &p) -> bool { return FileExists(p); });
}

template <typename Manager>
bool OfflineWenetCtcModelConfig::Validate(Manager *mgr) const {
  return ValidateOfflineWenetCtcModelConfig(
      *this,
      [mgr](const std::string &p) -> bool { return FileExists(mgr, p); });
}

#if __ANDROID_API__ >= 9
template bool OfflineWenetCtcModelConfig::Validate(AAssetManager *mgr) const;
#endif

#if __OHOS__
template bool OfflineWenetCtcModelConfig::Validate(
    NativeResourceManager *mgr) const;
#endif

std::string OfflineWenetCtcModelConfig::ToString() const {
  std::ostringstream os;

  os << "OfflineWenetCtcModelConfig(";
  os << "model=\"" << model << "\")";

  return os.str();
}

}  // namespace sherpa_onnx
