// sherpa-onnx/csrc/offline-moonshine-model-config.cc
//
// Copyright (c)  2024  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-moonshine-model-config.h"

#include <string>
#include <vector>

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

static bool IsQnnModelLibFile(const std::string &filename) {
  return EndsWith(filename, ".so");
}

static bool IsQnnMoonshineArtifact(const OfflineMoonshineModelConfig &config) {
  return IsQnnModelLibFile(config.encoder) ||
         IsQnnModelLibFile(config.decoder) ||
         !config.qnn_config.context_binary.empty();
}

static bool ValidateQnnContextBinaries(const std::string &context_binary) {
  if (context_binary.empty()) {
    return true;
  }

  std::vector<std::string> filenames;
  SplitStringToVector(context_binary, ",", true, &filenames);
  if (filenames.size() != 2) {
    SHERPA_ONNX_LOGE(
        "For moonshine with QNN, you should provide 2 context "
        "binaries separated by commas (encoder,decoder). Given '%s'",
        context_binary.c_str());
    return false;
  }

  return true;
}

void OfflineMoonshineModelConfig::Register(ParseOptions *po) {
  po->Register(
      "moonshine-preprocessor", &preprocessor,
      "Path to onnx preprocessor of moonshine v1, e.g., preprocess.onnx");

  po->Register("moonshine-encoder", &encoder,
               "Path to moonshine encoder. Can be an ONNX model (v1 or v2) "
               "or a QNN model library (*.so) when no context binary is "
               "provided.");

  po->Register("moonshine-uncached-decoder", &uncached_decoder,
               "Path to onnx uncached_decoder of moonshine v1, e.g., "
               "uncached_decode.onnx");

  po->Register(
      "moonshine-cached-decoder", &cached_decoder,
      "Path to onnx cached_decoder of moonshine v1, e.g., cached_decode.onnx");

  po->Register("moonshine-merged-decoder", &merged_decoder,
               "Path to moonshine v2 merged decoder ONNX model "
               "(decoder_model_merged.onnx).");

  po->Register("moonshine-decoder", &decoder,
               "Path to moonshine decoder for QNN. Can be a model library "
               "(*.so) when no context binary is provided.");

  std::string prefix = "moonshine";
  ParseOptions p(prefix, po);
  qnn_config.Register(&p);
}

// 'exists' resolves a path either against the file system or against a
// resource manager. 'validate_qnn' validates the QNN config.
template <typename Exists, typename ValidateQnn>
static bool ValidateOfflineMoonshineModelConfig(
    const OfflineMoonshineModelConfig &config, const Exists &exists,
    const ValidateQnn &validate_qnn) {
  bool uses_qnn = IsQnnMoonshineArtifact(config);

  if (uses_qnn) {
    if (!ValidateQnnContextBinaries(config.qnn_config.context_binary)) {
      return false;
    }

    if (!validate_qnn()) {
      return false;
    }

    // Parse context binaries to check each independently
    std::vector<std::string> context_filenames;
    if (!config.qnn_config.context_binary.empty()) {
      SplitStringToVector(config.qnn_config.context_binary, ",", true,
                          &context_filenames);
    }

    bool has_encoder_context =
        context_filenames.size() == 2 && FileExists(context_filenames[0]);
    bool has_decoder_context =
        context_filenames.size() == 2 && FileExists(context_filenames[1]);

    if (!has_encoder_context) {
      if (config.encoder.empty()) {
        SHERPA_ONNX_LOGE(
            "Please provide --moonshine-encoder or encoder context binary");
        return false;
      }
    }

    if (!has_decoder_context) {
      if (config.decoder.empty()) {
        SHERPA_ONNX_LOGE(
            "Please provide --moonshine-decoder or decoder context binary");
        return false;
      }
    }

    return true;
  }

  // Non-QNN path: both v1 and v2 require an encoder model
  if (config.encoder.empty()) {
    SHERPA_ONNX_LOGE("Please provide --moonshine-encoder");
    return false;
  }

  if (!exists(config.encoder)) {
    SHERPA_ONNX_LOGE("moonshine encoder file '%s' does not exist",
                     config.encoder.c_str());
    return false;
  }

  if (config.merged_decoder.empty()) {
    // for v1
    if (config.preprocessor.empty()) {
      SHERPA_ONNX_LOGE(
          "Please provide --moonshine-preprocessor for v1 or "
          "--moonshine-merged-decoder for v2");
      return false;
    }

    if (!exists(config.preprocessor)) {
      SHERPA_ONNX_LOGE("moonshine preprocessor file '%s' does not exist",
                       config.preprocessor.c_str());
      return false;
    }

    if (config.uncached_decoder.empty()) {
      SHERPA_ONNX_LOGE("Please provide --moonshine-uncached-decoder for v1");
      return false;
    }

    if (!exists(config.uncached_decoder)) {
      SHERPA_ONNX_LOGE("moonshine uncached decoder file '%s' does not exist",
                       config.uncached_decoder.c_str());
      return false;
    }

    if (config.cached_decoder.empty()) {
      SHERPA_ONNX_LOGE("Please provide --moonshine-cached-decoder for v1");
      return false;
    }

    if (!exists(config.cached_decoder)) {
      SHERPA_ONNX_LOGE("moonshine cached decoder file '%s' does not exist",
                       config.cached_decoder.c_str());
      return false;
    }
  } else {
    // v2
    if (!config.preprocessor.empty()) {
      SHERPA_ONNX_LOGE("Please don't provide preprocessor for moonshine v2");
      return false;
    }

    if (!config.uncached_decoder.empty()) {
      SHERPA_ONNX_LOGE(
          "Please don't provide uncached decoder for moonshine v2");
      return false;
    }

    if (!config.cached_decoder.empty()) {
      SHERPA_ONNX_LOGE("Please don't provide cached decoder for moonshine v2");
      return false;
    }

    if (!exists(config.merged_decoder)) {
      SHERPA_ONNX_LOGE(
          "moonshine v2 merged_decoder decoder file '%s' does not exist",
          config.merged_decoder.c_str());
      return false;
    }
  }

  return true;
}

bool OfflineMoonshineModelConfig::Validate() const {
  return ValidateOfflineMoonshineModelConfig(
      *this, [](const std::string &p) -> bool { return FileExists(p); },
      [this]() -> bool { return qnn_config.Validate(); });
}

template <typename Manager>
bool OfflineMoonshineModelConfig::Validate(Manager *mgr) const {
  return ValidateOfflineMoonshineModelConfig(
      *this, [mgr](const std::string &p) -> bool { return FileExists(mgr, p); },
      // QNN models are not supported from a resource manager: their files
      // are always read from the file system, so the QNN config is checked
      // against the file system in both cases.
      [this]() -> bool { return qnn_config.Validate(); });
}

#if __ANDROID_API__ >= 9
template bool OfflineMoonshineModelConfig::Validate(AAssetManager *mgr) const;
#endif

#if __OHOS__
template bool OfflineMoonshineModelConfig::Validate(
    NativeResourceManager *mgr) const;
#endif

std::string OfflineMoonshineModelConfig::ToString() const {
  std::ostringstream os;

  os << "OfflineMoonshineModelConfig(";
  os << "preprocessor=\"" << preprocessor << "\", ";
  os << "encoder=\"" << encoder << "\", ";
  os << "uncached_decoder=\"" << uncached_decoder << "\", ";
  os << "cached_decoder=\"" << cached_decoder << "\", ";
  os << "merged_decoder=\"" << merged_decoder << "\", ";
  os << "decoder=\"" << decoder << "\", ";
  if (!qnn_config.backend_lib.empty()) {
    os << "qnn_config=" << qnn_config.ToString() << ", ";
  }
  os << ")";

  return os.str();
}

}  // namespace sherpa_onnx
