// sherpa-onnx/csrc/offline-dolphin-model-config.cc
//
// Copyright (c)  2025  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-dolphin-model-config.h"

#include <string>

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"

namespace sherpa_onnx {

void OfflineDolphinModelConfig::Register(ParseOptions *po) {
  po->Register("dolphin-model", &model,
               "Path to model.onnx of Dolphin CTC branch.");
}

// 'exists' resolves a path either against the file system or against a
// resource manager.
template <typename Exists>
static bool ValidateOfflineDolphinModelConfig(
    const OfflineDolphinModelConfig &config, const Exists &exists) {
  if (!exists(config.model)) {
    SHERPA_ONNX_LOGE("Dolphin model '%s' does not exist", config.model.c_str());
    return false;
  }

  return true;
}

bool OfflineDolphinModelConfig::Validate() const {
  return ValidateOfflineDolphinModelConfig(
      *this, [](const std::string &p) -> bool { return FileExists(p); });
}

template <typename Manager>
bool OfflineDolphinModelConfig::Validate(Manager *mgr) const {
  return ValidateOfflineDolphinModelConfig(
      *this,
      [mgr](const std::string &p) -> bool { return FileExists(mgr, p); });
}

#if __ANDROID_API__ >= 9
template bool OfflineDolphinModelConfig::Validate(AAssetManager *mgr) const;
#endif

#if __OHOS__
template bool OfflineDolphinModelConfig::Validate(
    NativeResourceManager *mgr) const;
#endif

std::string OfflineDolphinModelConfig::ToString() const {
  std::ostringstream os;

  os << "OfflineDolphinModelConfig(";
  os << "model=\"" << model << "\")";

  return os.str();
}

}  // namespace sherpa_onnx
