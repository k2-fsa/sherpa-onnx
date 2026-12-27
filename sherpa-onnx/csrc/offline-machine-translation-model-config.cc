// sherpa-onnx/csrc/offline-machine-translation-model-config.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-machine-translation-model-config.h"

#include <sstream>
#include <string>

#include "sherpa-onnx/csrc/macros.h"

#if __ANDROID_API__ >= 9
#include "android/asset_manager.h"
#endif

#if __OHOS__
#include "rawfile/raw_file_manager.h"
#endif

namespace sherpa_onnx {

void OfflineMachineTranslationModelConfig::Register(ParseOptions *po) {
  voxnexus.Register(po);

  po->Register("num-threads", &num_threads,
               "Number of threads to run the translation model");

  po->Register("provider", &provider, "Execution provider: cpu, cuda, coreml");

  po->Register("debug", &debug, "Print model information while loading");
}

// Share execution checks across filesystem and resource-manager validation.
template <typename ValidateModel>
static bool ValidateOfflineMachineTranslationModelConfig(
    const OfflineMachineTranslationModelConfig &config,
    const ValidateModel &validate_model) {
  if (config.num_threads < 1) {
    SHERPA_ONNX_LOGE("--num-threads must be greater than 0. Given: %d",
                     config.num_threads);
    return false;
  }

  return validate_model(config.voxnexus);
}

bool OfflineMachineTranslationModelConfig::Validate() const {
  return ValidateOfflineMachineTranslationModelConfig(
      *this, [](const auto &model) -> bool { return model.Validate(); });
}

template <typename Manager>
bool OfflineMachineTranslationModelConfig::Validate(Manager *mgr) const {
  return ValidateOfflineMachineTranslationModelConfig(
      *this, [mgr](const auto &model) -> bool { return model.Validate(mgr); });
}

#if __ANDROID_API__ >= 9
template bool OfflineMachineTranslationModelConfig::Validate(
    AAssetManager *mgr) const;
#endif

#if __OHOS__
template bool OfflineMachineTranslationModelConfig::Validate(
    NativeResourceManager *mgr) const;
#endif

std::string OfflineMachineTranslationModelConfig::ToString() const {
  std::ostringstream os;

  os << "OfflineMachineTranslationModelConfig(";
  os << "voxnexus=" << voxnexus.ToString() << ", ";
  os << "num_threads=" << num_threads << ", ";
  os << "provider=\"" << provider << "\", ";
  os << "debug=" << (debug ? "True" : "False") << ")";

  return os.str();
}

}  // namespace sherpa_onnx
