// sherpa-onnx/csrc/offline-transducer-model-config.cc
//
// Copyright (c)  2023  Xiaomi Corporation
#include "sherpa-onnx/csrc/offline-transducer-model-config.h"

#include <sstream>
#include <string>
#include <vector>

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

static bool IsQnnModelLibFile(const std::string &filename) {
  return EndsWith(filename, ".so");
}

bool IsQnnTransducerArtifact(const OfflineTransducerModelConfig &config) {
  return IsQnnModelLibFile(config.encoder_filename) ||
         IsQnnModelLibFile(config.decoder_filename) ||
         IsQnnModelLibFile(config.joiner_filename) ||
         !config.qnn_config.context_binary.empty();
}

bool IsQnnTransducerEncoderOnly(const OfflineTransducerModelConfig &config) {
  const auto &binary = config.qnn_config.context_binary;
  return !binary.empty() && binary.find(',') == std::string::npos &&
         EndsWith(config.decoder_filename, ".onnx") &&
         EndsWith(config.joiner_filename, ".onnx");
}

static bool ValidateQnnContextBinaries(const std::string &context_binary,
                                       std::vector<std::string> &filenames) {
  filenames.clear();

  if (context_binary.empty()) {
    return true;
  }

  SplitStringToVector(context_binary, ",", true, &filenames);
  if (filenames.size() != 3) {
    SHERPA_ONNX_LOGE(
        "For offline transducer with QNN, you should provide 3 context "
        "binaries separated by commas, or 1 for the encoder plus decoder.onnx "
        "and joiner.onnx. Given '%s'",
        context_binary.c_str());
    return false;
  }

  return true;
}

void OfflineTransducerModelConfig::Register(ParseOptions *po) {
  po->Register("encoder", &encoder_filename, "Path to encoder.onnx");
  po->Register("decoder", &decoder_filename, "Path to decoder.onnx");
  po->Register("joiner", &joiner_filename, "Path to joiner.onnx");

  ParseOptions p("transducer", po);
  qnn_config.Register(&p);
}

// 'exists' resolves a path either against the file system or against a
// resource manager. 'validate_qnn' validates the QNN config.
template <typename Exists, typename ValidateQnn>
static bool ValidateOfflineTransducerModelConfig(
    const OfflineTransducerModelConfig &config, const Exists &exists,
    const ValidateQnn &validate_qnn) {
  bool uses_qnn = IsQnnTransducerArtifact(config);

  bool encoder_only = IsQnnTransducerEncoderOnly(config);

  if (encoder_only) {
    const auto &binary = config.qnn_config.context_binary;
    if (!EndsWith(binary, ".bin")) {
      SHERPA_ONNX_LOGE("QNN context binary should end with .bin. Given '%s'",
                       binary.c_str());
      return false;
    }

    if (!FileExists(binary)) {
      SHERPA_ONNX_LOGE("transducer QNN encoder: '%s' does not exist",
                       binary.c_str());
      return false;
    }
  } else if (uses_qnn) {
    std::vector<std::string> context_binaries;
    if (!ValidateQnnContextBinaries(config.qnn_config.context_binary,
                                    context_binaries)) {
      return false;
    }

    bool need_model_libs = context_binaries.empty();
    for (const auto &name : context_binaries) {
      if (!FileExists(name)) {
        need_model_libs = true;
        break;
      }
    }

    if (need_model_libs) {
      if (!EndsWith(config.encoder_filename, ".so") ||
          !EndsWith(config.decoder_filename, ".so") ||
          !EndsWith(config.joiner_filename, ".so")) {
        SHERPA_ONNX_LOGE(
            "For offline transducer with QNN, encoder/decoder/joiner should be "
            "*.so when context binaries are missing. Given encoder: '%s', "
            "decoder: '%s', joiner: '%s'",
            config.encoder_filename.c_str(), config.decoder_filename.c_str(),
            config.joiner_filename.c_str());
        return false;
      }

      if (!FileExists(config.encoder_filename)) {
        SHERPA_ONNX_LOGE("transducer encoder: '%s' does not exist",
                         config.encoder_filename.c_str());
        return false;
      }

      if (!FileExists(config.decoder_filename)) {
        SHERPA_ONNX_LOGE("transducer decoder: '%s' does not exist",
                         config.decoder_filename.c_str());
        return false;
      }

      if (!FileExists(config.joiner_filename)) {
        SHERPA_ONNX_LOGE("transducer joiner: '%s' does not exist",
                         config.joiner_filename.c_str());
        return false;
      }
    }

    for (const auto &name : context_binaries) {
      if (FileExists(name) && !EndsWith(name, ".bin")) {
        SHERPA_ONNX_LOGE("QNN context binary should end with .bin. Given '%s'",
                         name.c_str());
        return false;
      }
    }

    return validate_qnn();
  }

  if (!encoder_only && !exists(config.encoder_filename)) {
    SHERPA_ONNX_LOGE("transducer encoder: '%s' does not exist",
                     config.encoder_filename.c_str());
    return false;
  }

  if (!exists(config.decoder_filename)) {
    SHERPA_ONNX_LOGE("transducer decoder: '%s' does not exist",
                     config.decoder_filename.c_str());
    return false;
  }

  if (!exists(config.joiner_filename)) {
    SHERPA_ONNX_LOGE("transducer joiner: '%s' does not exist",
                     config.joiner_filename.c_str());
    return false;
  }

  return encoder_only ? validate_qnn() : true;
}

bool OfflineTransducerModelConfig::Validate() const {
  return ValidateOfflineTransducerModelConfig(
      *this, [](const std::string &p) -> bool { return FileExists(p); },
      [this]() -> bool { return qnn_config.Validate(); });
}

template <typename Manager>
bool OfflineTransducerModelConfig::Validate(Manager *mgr) const {
  return ValidateOfflineTransducerModelConfig(
      *this, [mgr](const std::string &p) -> bool { return FileExists(mgr, p); },
      // QNN models are not supported from a resource manager: their files
      // are always read from the file system, so the QNN config is checked
      // against the file system in both cases.
      [this]() -> bool { return qnn_config.Validate(); });
}

#if __ANDROID_API__ >= 9
template bool OfflineTransducerModelConfig::Validate(AAssetManager *mgr) const;
#endif

#if __OHOS__
template bool OfflineTransducerModelConfig::Validate(
    NativeResourceManager *mgr) const;
#endif

std::string OfflineTransducerModelConfig::ToString() const {
  std::ostringstream os;

  os << "OfflineTransducerModelConfig(";
  os << "encoder_filename=\"" << encoder_filename << "\", ";
  os << "decoder_filename=\"" << decoder_filename << "\", ";
  os << "joiner_filename=\"" << joiner_filename << "\"";
  if (!qnn_config.backend_lib.empty()) {
    os << ", qnn_config=" << qnn_config.ToString();
  }
  os << ")";

  return os.str();
}

}  // namespace sherpa_onnx
