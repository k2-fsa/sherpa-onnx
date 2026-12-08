// sherpa-onnx/csrc/offline-fire-red-asr-ctc-model-config.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-fire-red-asr-ctc-model-config.h"

#include <sstream>
#include <string>

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"

namespace sherpa_onnx {

void OfflineFireRedAsrCtcModelConfig::Register(ParseOptions *po) {
  po->Register(
      "fire-red-asr-ctc", &model,
      "Path to model.onnx from FireRedASR CTC. "
      "Please see "
      "https://k2-fsa.github.io/sherpa/onnx/FireRedAsr/pretrained.html "
      "for available FireRedASR CTC models");
}

// 'exists' resolves a path either against the file system or against a
// resource manager.
template <typename Exists>
static bool ValidateOfflineFireRedAsrCtcModelConfig(
    const OfflineFireRedAsrCtcModelConfig &config, const Exists &exists) {
  if (!exists(config.model)) {
    SHERPA_ONNX_LOGE("FireRedASR CTC model: '%s' does not exist",
                     config.model.c_str());
    return false;
  }

  return true;
}

bool OfflineFireRedAsrCtcModelConfig::Validate() const {
  return ValidateOfflineFireRedAsrCtcModelConfig(
      *this, [](const std::string &p) -> bool { return FileExists(p); });
}

template <typename Manager>
bool OfflineFireRedAsrCtcModelConfig::Validate(Manager *mgr) const {
  return ValidateOfflineFireRedAsrCtcModelConfig(
      *this,
      [mgr](const std::string &p) -> bool { return FileExists(mgr, p); });
}

#if __ANDROID_API__ >= 9
template bool OfflineFireRedAsrCtcModelConfig::Validate(
    AAssetManager *mgr) const;
#endif

#if __OHOS__
template bool OfflineFireRedAsrCtcModelConfig::Validate(
    NativeResourceManager *mgr) const;
#endif

std::string OfflineFireRedAsrCtcModelConfig::ToString() const {
  std::ostringstream os;

  os << "OfflineFireRedAsrCtcModelConfig(";
  os << "model=\"" << model << "\")";

  return os.str();
}

}  // namespace sherpa_onnx
