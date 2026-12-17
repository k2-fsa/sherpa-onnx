// sherpa-onnx/csrc/offline-sense-voice-model-config.cc
//
// Copyright (c)  2023  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-sense-voice-model-config.h"

#include <string>

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

void OfflineSenseVoiceModelConfig::Register(ParseOptions *po) {
  po->Register("sense-voice-model", &model,
               "Path to SenseVoice model (.onnx or .ort).");
  po->Register(
      "sense-voice-language", &language,
      "Valid values: auto, zh, en, ja, ko, yue. If left empty, auto is used");
  po->Register(
      "sense-voice-use-itn", &use_itn,
      "True to enable inverse text normalization. False to disable it.");

  std::string prefix = "sense-voice";
  ParseOptions p(prefix, po);

  qnn_config.Register(&p);
}

// 'exists' resolves a path either against the file system or against a
// resource manager. 'validate_qnn' validates the QNN config.
template <typename Exists, typename ValidateQnn>
static bool ValidateOfflineSenseVoiceModelConfig(
    const OfflineSenseVoiceModelConfig &config, const Exists &exists,
    const ValidateQnn &validate_qnn) {
  if (config.qnn_config.context_binary.empty()) {
    if (config.model.empty()) {
      SHERPA_ONNX_LOGE("Please provide a senseVoice model");
      return false;
    }

    if (!exists(config.model)) {
      SHERPA_ONNX_LOGE("SenseVoice model '%s' does not exist",
                       config.model.c_str());
      return false;
    }
  }

  if (!config.language.empty()) {
    if (config.language != "auto" && config.language != "zh" &&
        config.language != "en" && config.language != "ja" &&
        config.language != "ko" && config.language != "yue") {
      SHERPA_ONNX_LOGE(
          "Invalid sense-voice-language: '%s'. Valid values are: auto, zh, en, "
          "ja, ko, yue. Or you can leave it empty to use 'auto'",
          config.language.c_str());

      return false;
    }
  }

  if (config.model.empty() && !config.qnn_config.context_binary.empty()) {
    // we require that the context_binary exists
    if (!FileExists(config.qnn_config.context_binary)) {
      SHERPA_ONNX_LOGE(
          "Model is empty, but you provide a context binary that does not "
          "exist");
      return false;
    }
  }

  if (EndsWith(config.model, ".so") || EndsWith(config.model, ".bin") ||
      (config.model.empty() && !config.qnn_config.context_binary.empty())) {
    return validate_qnn();
  }

  return true;
}

bool OfflineSenseVoiceModelConfig::Validate() const {
  return ValidateOfflineSenseVoiceModelConfig(
      *this, [](const std::string &p) -> bool { return FileExists(p); },
      [this]() -> bool { return qnn_config.Validate(); });
}

template <typename Manager>
bool OfflineSenseVoiceModelConfig::Validate(Manager *mgr) const {
  return ValidateOfflineSenseVoiceModelConfig(
      *this, [mgr](const std::string &p) -> bool { return FileExists(mgr, p); },
      // QNN models are not supported from a resource manager: their files
      // are always read from the file system, so the QNN config is checked
      // against the file system in both cases.
      [this]() -> bool { return qnn_config.Validate(); });
}

#if __ANDROID_API__ >= 9
template bool OfflineSenseVoiceModelConfig::Validate(AAssetManager *mgr) const;
#endif

#if __OHOS__
template bool OfflineSenseVoiceModelConfig::Validate(
    NativeResourceManager *mgr) const;
#endif

std::string OfflineSenseVoiceModelConfig::ToString() const {
  std::ostringstream os;

  os << "OfflineSenseVoiceModelConfig(";
  os << "model=\"" << model << "\", ";

  if (!qnn_config.backend_lib.empty()) {
    os << "qnn_config=" << qnn_config.ToString() << ", ";
  }

  os << "language=\"" << language << "\", ";
  os << "use_itn=" << (use_itn ? "True" : "False") << ")";

  return os.str();
}

}  // namespace sherpa_onnx
