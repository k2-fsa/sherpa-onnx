// sherpa-onnx/csrc/offline-machine-translation-voxnexus-model-config.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-machine-translation-voxnexus-model-config.h"

#include <initializer_list>
#include <sstream>
#include <string>

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"

namespace sherpa_onnx {

void OfflineMachineTranslationVoxNexusModelConfig::Register(ParseOptions *po) {
  po->Register("voxnexus-mt-encoder", &encoder,
               "Path to the VoxNexus-MT encoder ONNX model");

  po->Register("voxnexus-mt-decoder", &decoder,
               "Path to the VoxNexus-MT decoder ONNX model");

  po->Register("voxnexus-mt-tokenizer", &tokenizer,
               "Path to the VoxNexus-MT tokenizer.json");
}

// Resolve model paths against the filesystem or platform resource root.
template <typename Exists>
static bool ValidateVoxNexusModelConfig(
    const OfflineMachineTranslationVoxNexusModelConfig &config,
    const Exists &exists) {
  if (config.encoder.empty() || config.decoder.empty() ||
      config.tokenizer.empty()) {
    SHERPA_ONNX_LOGE(
        "Please provide --voxnexus-mt-encoder, "
        "--voxnexus-mt-decoder and --voxnexus-mt-tokenizer");
    return false;
  }

  for (const auto *path :
       {&config.encoder, &config.decoder, &config.tokenizer}) {
    if (!exists(*path)) {
      SHERPA_ONNX_LOGE("Model file does not exist: '%s'", path->c_str());
      return false;
    }
  }

  return true;
}

bool OfflineMachineTranslationVoxNexusModelConfig::Validate() const {
  return ValidateVoxNexusModelConfig(
      *this, [](const std::string &path) -> bool { return FileExists(path); });
}

template <typename Manager>
bool OfflineMachineTranslationVoxNexusModelConfig::Validate(
    Manager *mgr) const {
  return ValidateVoxNexusModelConfig(
      *this,
      [mgr](const std::string &path) -> bool { return FileExists(mgr, path); });
}

#if __ANDROID_API__ >= 9
template bool OfflineMachineTranslationVoxNexusModelConfig::Validate(
    AAssetManager *mgr) const;
#endif

#if __OHOS__
template bool OfflineMachineTranslationVoxNexusModelConfig::Validate(
    NativeResourceManager *mgr) const;
#endif

std::string OfflineMachineTranslationVoxNexusModelConfig::ToString() const {
  std::ostringstream os;

  os << "OfflineMachineTranslationVoxNexusModelConfig(";
  os << "encoder=\"" << encoder << "\", ";
  os << "decoder=\"" << decoder << "\", ";
  os << "tokenizer=\"" << tokenizer << "\")";

  return os.str();
}

}  // namespace sherpa_onnx
