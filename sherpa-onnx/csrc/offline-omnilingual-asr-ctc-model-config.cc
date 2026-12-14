// sherpa-onnx/csrc/offline-omnilingual-asr-ctc-model-config.cc
//
// Copyright (c)  2025  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-omnilingual-asr-ctc-model-config.h"

#include <string>

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"

namespace sherpa_onnx {

void OfflineOmnilingualAsrCtcModelConfig::Register(ParseOptions *po) {
  po->Register("omnilingual-asr-model", &model,
               "Path to Omnilingual ASR CTC model");
}

// 'exists' resolves a path either against the file system or against a
// resource manager.
template <typename Exists>
static bool ValidateOfflineOmnilingualAsrCtcModelConfig(
    const OfflineOmnilingualAsrCtcModelConfig &config, const Exists &exists) {
  if (!exists(config.model)) {
    SHERPA_ONNX_LOGE("Omnilingual ASR CTC model file '%s' does not exist",
                     config.model.c_str());
    return false;
  }

  return true;
}

bool OfflineOmnilingualAsrCtcModelConfig::Validate() const {
  return ValidateOfflineOmnilingualAsrCtcModelConfig(
      *this, [](const std::string &p) -> bool { return FileExists(p); });
}

template <typename Manager>
bool OfflineOmnilingualAsrCtcModelConfig::Validate(Manager *mgr) const {
  return ValidateOfflineOmnilingualAsrCtcModelConfig(
      *this,
      [mgr](const std::string &p) -> bool { return FileExists(mgr, p); });
}

#if __ANDROID_API__ >= 9
template bool OfflineOmnilingualAsrCtcModelConfig::Validate(
    AAssetManager *mgr) const;
#endif

#if __OHOS__
template bool OfflineOmnilingualAsrCtcModelConfig::Validate(
    NativeResourceManager *mgr) const;
#endif

std::string OfflineOmnilingualAsrCtcModelConfig::ToString() const {
  std::ostringstream os;

  os << "OfflineOmnilingualAsrCtcModelConfig(";
  os << "model=\"" << model << "\")";

  return os.str();
}

}  // namespace sherpa_onnx
