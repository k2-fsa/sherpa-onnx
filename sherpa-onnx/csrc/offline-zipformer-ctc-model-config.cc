// sherpa-onnx/csrc/offline-zipformer-ctc-model-config.cc
//
// Copyright (c)  2023  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-zipformer-ctc-model-config.h"

#include <string>

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

void OfflineZipformerCtcModelConfig::Register(ParseOptions *po) {
  po->Register("zipformer-ctc-model", &model, "Path to zipformer CTC model");

  std::string prefix = "zipformer-ctc";
  ParseOptions p(prefix, po);

  qnn_config.Register(&p);
}

// 'exists' resolves a path either against the file system or against a
// resource manager. 'validate_qnn' validates the QNN config.
template <typename Exists, typename ValidateQnn>
static bool ValidateOfflineZipformerCtcModelConfig(
    const OfflineZipformerCtcModelConfig &config, const Exists &exists,
    const ValidateQnn &validate_qnn) {
  if (config.qnn_config.context_binary.empty()) {
    if (config.model.empty()) {
      SHERPA_ONNX_LOGE("Please provide a Zipformer CTC model");
      return false;
    }

    if (!exists(config.model)) {
      SHERPA_ONNX_LOGE("Zipformer CTC model '%s' does not exist",
                       config.model.c_str());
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

bool OfflineZipformerCtcModelConfig::Validate() const {
  return ValidateOfflineZipformerCtcModelConfig(
      *this, [](const std::string &p) -> bool { return FileExists(p); },
      [this]() -> bool { return qnn_config.Validate(); });
}

template <typename Manager>
bool OfflineZipformerCtcModelConfig::Validate(Manager *mgr) const {
  return ValidateOfflineZipformerCtcModelConfig(
      *this, [mgr](const std::string &p) -> bool { return FileExists(mgr, p); },
      // QNN models are not supported from a resource manager: their files
      // are always read from the file system, so the QNN config is checked
      // against the file system in both cases.
      [this]() -> bool { return qnn_config.Validate(); });
}

#if __ANDROID_API__ >= 9
template bool OfflineZipformerCtcModelConfig::Validate(
    AAssetManager *mgr) const;
#endif

#if __OHOS__
template bool OfflineZipformerCtcModelConfig::Validate(
    NativeResourceManager *mgr) const;
#endif

std::string OfflineZipformerCtcModelConfig::ToString() const {
  std::ostringstream os;

  os << "OfflineZipformerCtcModelConfig(";
  os << "model=\"" << model << "\"";

  if (!qnn_config.backend_lib.empty()) {
    os << ", qnn_config=" << qnn_config.ToString() << ", ";
  }

  os << ")";

  return os.str();
}

}  // namespace sherpa_onnx
