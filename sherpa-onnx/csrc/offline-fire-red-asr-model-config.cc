// sherpa-onnx/csrc/offline-fire-red-asr-model-config.cc
//
// Copyright (c)  2023  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-fire-red-asr-model-config.h"

#include <string>

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"

namespace sherpa_onnx {

void OfflineFireRedAsrModelConfig::Register(ParseOptions *po) {
  po->Register("fire-red-asr-encoder", &encoder,
               "Path to onnx encoder of FireRedAsr");

  po->Register("fire-red-asr-decoder", &decoder,
               "Path to onnx decoder of FireRedAsr");
}

// 'exists' resolves a path either against the file system or against a
// resource manager.
template <typename Exists>
static bool ValidateOfflineFireRedAsrModelConfig(
    const OfflineFireRedAsrModelConfig &config, const Exists &exists) {
  if (config.encoder.empty()) {
    SHERPA_ONNX_LOGE("Please provide --fire-red-asr-encoder");
    return false;
  }

  if (!exists(config.encoder)) {
    SHERPA_ONNX_LOGE("FireRedAsr encoder file '%s' does not exist",
                     config.encoder.c_str());
    return false;
  }

  if (config.decoder.empty()) {
    SHERPA_ONNX_LOGE("Please provide --fire-red-asr-decoder");
    return false;
  }

  if (!exists(config.decoder)) {
    SHERPA_ONNX_LOGE("FireRedAsr decoder file '%s' does not exist",
                     config.decoder.c_str());
    return false;
  }

  return true;
}

bool OfflineFireRedAsrModelConfig::Validate() const {
  return ValidateOfflineFireRedAsrModelConfig(
      *this, [](const std::string &p) -> bool { return FileExists(p); });
}

template <typename Manager>
bool OfflineFireRedAsrModelConfig::Validate(Manager *mgr) const {
  return ValidateOfflineFireRedAsrModelConfig(
      *this,
      [mgr](const std::string &p) -> bool { return FileExists(mgr, p); });
}

#if __ANDROID_API__ >= 9
template bool OfflineFireRedAsrModelConfig::Validate(AAssetManager *mgr) const;
#endif

#if __OHOS__
template bool OfflineFireRedAsrModelConfig::Validate(
    NativeResourceManager *mgr) const;
#endif

std::string OfflineFireRedAsrModelConfig::ToString() const {
  std::ostringstream os;

  os << "OfflineFireRedAsrModelConfig(";
  os << "encoder=\"" << encoder << "\", ";
  os << "decoder=\"" << decoder << "\")";

  return os.str();
}

}  // namespace sherpa_onnx
