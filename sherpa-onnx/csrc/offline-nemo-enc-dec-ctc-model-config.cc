// sherpa-onnx/csrc/offline-nemo-enc-dec-ctc-model-config.cc
//
// Copyright (c)  2023  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-nemo-enc-dec-ctc-model-config.h"

#include <string>

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

void OfflineNemoEncDecCtcModelConfig::Register(ParseOptions *po) {
  po->Register(
      "nemo-ctc-model", &model,
      "Path to NeMo CTC model. For qnn, use compiled model library "
      "(e.g. libmodel.so). For onnxruntime, use model.onnx.");

  std::string prefix = "nemo-ctc";
  ParseOptions p(prefix, po);

  qnn_config.Register(&p);
}

// 'exists' resolves a path either against the file system or against a
// resource manager. 'validate_qnn' validates the QNN config.
template <typename Exists, typename ValidateQnn>
static bool ValidateOfflineNemoEncDecCtcModelConfig(
    const OfflineNemoEncDecCtcModelConfig &config, const Exists &exists,
    const ValidateQnn &validate_qnn) {
  if (config.qnn_config.context_binary.empty()) {
    if (config.model.empty()) {
      SHERPA_ONNX_LOGE("Please provide a NeMo CTC model");
      return false;
    }

    if (!exists(config.model)) {
      SHERPA_ONNX_LOGE("NeMo model: '%s' does not exist", config.model.c_str());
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

bool OfflineNemoEncDecCtcModelConfig::Validate() const {
  return ValidateOfflineNemoEncDecCtcModelConfig(
      *this, [](const std::string &p) -> bool { return FileExists(p); },
      [this]() -> bool { return qnn_config.Validate(); });
}

template <typename Manager>
bool OfflineNemoEncDecCtcModelConfig::Validate(Manager *mgr) const {
  return ValidateOfflineNemoEncDecCtcModelConfig(
      *this, [mgr](const std::string &p) -> bool { return FileExists(mgr, p); },
      // QNN models are not supported from a resource manager: their files
      // are always read from the file system, so the QNN config is checked
      // against the file system in both cases.
      [this]() -> bool { return qnn_config.Validate(); });
}

#if __ANDROID_API__ >= 9
template bool OfflineNemoEncDecCtcModelConfig::Validate(
    AAssetManager *mgr) const;
#endif

#if __OHOS__
template bool OfflineNemoEncDecCtcModelConfig::Validate(
    NativeResourceManager *mgr) const;
#endif

std::string OfflineNemoEncDecCtcModelConfig::ToString() const {
  std::ostringstream os;

  os << "OfflineNemoEncDecCtcModelConfig(";
  os << "model=\"" << model << "\"";

  if (!qnn_config.backend_lib.empty()) {
    os << ", qnn_config=" << qnn_config.ToString() << ", ";
  }

  os << ")";

  return os.str();
}

}  // namespace sherpa_onnx
