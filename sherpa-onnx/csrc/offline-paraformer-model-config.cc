// sherpa-onnx/csrc/offline-paraformer-model-config.cc
//
// Copyright (c)  2023  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-paraformer-model-config.h"

#include <memory>
#include <string>
#include <vector>

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

void OfflineParaformerModelConfig::Register(ParseOptions *po) {
  po->Register(
      "paraformer", &model,
      "Path to model.onnx of Paraformer. If you use Ascend NPU, it is "
      "/path/to/encoder.om,/path/to/predictor.om,/path/to/decoder.om"
      "If you use RK NPU, it is "
      "/path/to/encoder.rknn,/path/to/predictor.rknn,/path/to/decoder.rknn");

  std::string prefix = "paraformer";
  ParseOptions p(prefix, po);

  qnn_config.Register(&p);
}

// 'exists' resolves a path either against the file system or against a
// resource manager. 'validate_qnn' validates the QNN config.
template <typename Exists, typename ValidateQnn>
static bool ValidateOfflineParaformerModelConfig(
    const OfflineParaformerModelConfig &config, const Exists &exists,
    const ValidateQnn &validate_qnn) {
  if (EndsWith(config.model, ".onnx")) {
    if (!exists(config.model)) {
      SHERPA_ONNX_LOGE("Paraformer model '%s' does not exist",
                       config.model.c_str());
      return false;
    }
    return true;
  }

  if (EndsWith(config.model, ".om")) {
    std::vector<std::string> filenames;
    SplitStringToVector(config.model, ",", false, &filenames);
    if (filenames.size() != 3 || !EndsWith(filenames[0], "encoder.om") ||
        !EndsWith(filenames[1], "predictor.om") ||
        !EndsWith(filenames[2], "decoder.om")) {
      SHERPA_ONNX_LOGE(
          "For Ascend NPU, you should pass "
          "/path/to/encoder.om,/path/to/predictor.om,/path/to/decoder.om. "
          "Given '%s'",
          config.model.c_str());
      return false;
    }

    for (const auto &name : filenames) {
      if (!FileExists(name)) {
        SHERPA_ONNX_LOGE("Paraformer model '%s' does not exist", name.c_str());
        return false;
      }
    }

    return true;
  }

  if (EndsWith(config.model, ".rknn")) {
    std::vector<std::string> filenames;
    SplitStringToVector(config.model, ",", false, &filenames);
    if (filenames.size() != 3 || !EndsWith(filenames[0], "encoder.rknn") ||
        !EndsWith(filenames[1], "predictor.rknn") ||
        !EndsWith(filenames[2], "decoder.rknn")) {
      SHERPA_ONNX_LOGE(
          "For RKNN, you should pass "
          "/path/encoder.rknn,/path/predictor.rknn,/path/decoder.rknn. "
          "Given '%s'",
          config.model.c_str());
      return false;
    }

    for (const auto &name : filenames) {
      if (!FileExists(name)) {
        SHERPA_ONNX_LOGE("Paraformer model '%s' does not exist", name.c_str());
        return false;
      }
    }

    return true;
  }

  if (EndsWith(config.model, ".so")) {
    std::vector<std::string> filenames;
    SplitStringToVector(config.model, ",", false, &filenames);
    if (filenames.size() != 3 || !EndsWith(filenames[0], "encoder.so") ||
        !EndsWith(filenames[1], "predictor.so") ||
        !EndsWith(filenames[2], "decoder.so")) {
      SHERPA_ONNX_LOGE(
          "For QNN, you should pass "
          "/path/libencoder.so,/path/libpredictor.so,/path/libdecoder.so. "
          "Given '%s'",
          config.model.c_str());
      return false;
    }

    for (const auto &name : filenames) {
      if (!FileExists(name)) {
        SHERPA_ONNX_LOGE("Paraformer model '%s' does not exist", name.c_str());
        return false;
      }
    }

    if (!validate_qnn()) {
      return false;
    }

    return true;
  }

  if (config.model.empty() && !config.qnn_config.context_binary.empty()) {
    // we require that the context_binary exists
    if (!FileExists(config.qnn_config.context_binary)) {
      SHERPA_ONNX_LOGE(
          "Model is empty, but you provide a context binary that does not "
          "exist");
      return false;
    }

    std::vector<std::string> filenames;
    SplitStringToVector(config.model, ",", false, &filenames);
    if (filenames.size() != 3) {
      SHERPA_ONNX_LOGE(
          "For Paraformer with QNN, you should pass "
          "/path/encoder.bin,/path/predictor.bin,/path/decoder.bin"
          "Given '%s'",
          config.model.c_str());
      return false;
    }

    for (const auto &name : filenames) {
      if (!FileExists(name)) {
        SHERPA_ONNX_LOGE("Paraformer context binary '%s' does not exist",
                         name.c_str());
        return false;
      }
    }

    if (!validate_qnn()) {
      return false;
    }

    return true;
  }

  SHERPA_ONNX_LOGE(
      "Please pass *.onnx, *.om, *.rknn, or *.so models. Given '%s'",
      config.model.c_str());
  return false;
}

bool OfflineParaformerModelConfig::Validate() const {
  return ValidateOfflineParaformerModelConfig(
      *this, [](const std::string &p) -> bool { return FileExists(p); },
      [this]() -> bool { return qnn_config.Validate(); });
}

template <typename Manager>
bool OfflineParaformerModelConfig::Validate(Manager *mgr) const {
  return ValidateOfflineParaformerModelConfig(
      *this, [mgr](const std::string &p) -> bool { return FileExists(mgr, p); },
      // QNN models are not supported from a resource manager: their files
      // are always read from the file system, so the QNN config is checked
      // against the file system in both cases.
      [this]() -> bool { return qnn_config.Validate(); });
}

#if __ANDROID_API__ >= 9
template bool OfflineParaformerModelConfig::Validate(AAssetManager *mgr) const;
#endif

#if __OHOS__
template bool OfflineParaformerModelConfig::Validate(
    NativeResourceManager *mgr) const;
#endif

std::string OfflineParaformerModelConfig::ToString() const {
  std::ostringstream os;

  os << "OfflineParaformerModelConfig(";
  os << "model=\"" << model << "\"";

  if (!qnn_config.backend_lib.empty()) {
    os << ", qnn_config=" << qnn_config.ToString();
  }

  os << ")";

  return os.str();
}

}  // namespace sherpa_onnx
