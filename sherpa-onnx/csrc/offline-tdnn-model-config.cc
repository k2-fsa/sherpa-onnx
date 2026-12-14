// sherpa-onnx/csrc/offline-tdnn-model-config.cc
//
// Copyright (c)  2023  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-tdnn-model-config.h"

#include <string>

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"

namespace sherpa_onnx {

void OfflineTdnnModelConfig::Register(ParseOptions *po) {
  po->Register("tdnn-model", &model, "Path to onnx model");
}

// 'exists' resolves a path either against the file system or against a
// resource manager.
template <typename Exists>
static bool ValidateOfflineTdnnModelConfig(const OfflineTdnnModelConfig &config,
                                           const Exists &exists) {
  if (!exists(config.model)) {
    SHERPA_ONNX_LOGE("tdnn model file %s does not exist", config.model.c_str());
    return false;
  }

  return true;
}

bool OfflineTdnnModelConfig::Validate() const {
  return ValidateOfflineTdnnModelConfig(
      *this, [](const std::string &p) -> bool { return FileExists(p); });
}

template <typename Manager>
bool OfflineTdnnModelConfig::Validate(Manager *mgr) const {
  return ValidateOfflineTdnnModelConfig(
      *this,
      [mgr](const std::string &p) -> bool { return FileExists(mgr, p); });
}

#if __ANDROID_API__ >= 9
template bool OfflineTdnnModelConfig::Validate(AAssetManager *mgr) const;
#endif

#if __OHOS__
template bool OfflineTdnnModelConfig::Validate(
    NativeResourceManager *mgr) const;
#endif

std::string OfflineTdnnModelConfig::ToString() const {
  std::ostringstream os;

  os << "OfflineTdnnModelConfig(";
  os << "model=\"" << model << "\")";

  return os.str();
}

}  // namespace sherpa_onnx
