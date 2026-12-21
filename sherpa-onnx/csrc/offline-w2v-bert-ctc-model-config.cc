// sherpa-onnx/csrc/offline-w2v-bert-ctc-model-config.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/offline-w2v-bert-ctc-model-config.h"

#include <sstream>
#include <string>

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"

namespace sherpa_onnx {

void OfflineW2vBertCtcModelConfig::Register(ParseOptions *po) {
  po->Register("w2v-bert-ctc", &model,
               "Path to model.onnx of a w2v-BERT 2.0 CTC model. Please see "
               "scripts/w2v-bert/README.md for how to export one. "
               "If --provider=litert, it is the .tflite model; you can "
               "provide multiple .tflite models separated by commas");
}

// 'exists' resolves a path either against the file system or against a
// resource manager.
template <typename Exists>
static bool ValidateOfflineW2vBertCtcModelConfig(
    const OfflineW2vBertCtcModelConfig &config, const Exists &exists) {
  if (!exists(config.model)) {
    SHERPA_ONNX_LOGE("w2v-BERT CTC model: '%s' does not exist",
                     config.model.c_str());
    return false;
  }

  return true;
}

bool OfflineW2vBertCtcModelConfig::Validate() const {
  return ValidateOfflineW2vBertCtcModelConfig(
      *this, [](const std::string &p) -> bool { return FileExists(p); });
}

template <typename Manager>
bool OfflineW2vBertCtcModelConfig::Validate(Manager *mgr) const {
  return ValidateOfflineW2vBertCtcModelConfig(
      *this,
      [mgr](const std::string &p) -> bool { return FileExists(mgr, p); });
}

#if __ANDROID_API__ >= 9
template bool OfflineW2vBertCtcModelConfig::Validate(AAssetManager *mgr) const;
#endif

#if __OHOS__
template bool OfflineW2vBertCtcModelConfig::Validate(
    NativeResourceManager *mgr) const;
#endif

std::string OfflineW2vBertCtcModelConfig::ToString() const {
  std::ostringstream os;

  os << "OfflineW2vBertCtcModelConfig(";
  os << "model=\"" << model << "\")";

  return os.str();
}

}  // namespace sherpa_onnx
