// sherpa-onnx/csrc/offline-lm-config.cc
//
// Copyright (c)  2023  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-lm-config.h"

#include <string>

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"

namespace sherpa_onnx {

void OfflineLMConfig::Register(ParseOptions *po) {
  po->Register("lm", &model, "Path to LM model.");
  po->Register("lm-scale", &scale, "LM scale.");
  po->Register("lm-num-threads", &lm_num_threads,
               "Number of threads to run the neural network of LM model");
  po->Register("lm-provider", &lm_provider,
               "Specify a provider to LM model use: cpu, cuda, coreml");
  po->Register("lodr-fst", &lodr_fst, "Path to LODR FST model.");
  po->Register("lodr-scale", &lodr_scale, "LODR scale.");
  po->Register("lodr-backoff-id", &lodr_backoff_id,
               "ID of the backoff in the LODR FST. -1 means autodetect");
}

// 'exists' resolves a path either against the file system or against a
// resource manager.
template <typename Exists>
static bool ValidateOfflineLMConfig(const OfflineLMConfig &config,
                                    const Exists &exists) {
  if (!exists(config.model)) {
    SHERPA_ONNX_LOGE("'%s' does not exist", config.model.c_str());
    return false;
  }

  // The LODR FST is always read from the file system, also when the LM is
  // created from a resource manager (see OfflineLM).
  if (!config.lodr_fst.empty() && !FileExists(config.lodr_fst)) {
    SHERPA_ONNX_LOGE("'%s' does not exist", config.lodr_fst.c_str());
    return false;
  }

  return true;
}

bool OfflineLMConfig::Validate() const {
  return ValidateOfflineLMConfig(
      *this, [](const std::string &p) -> bool { return FileExists(p); });
}

template <typename Manager>
bool OfflineLMConfig::Validate(Manager *mgr) const {
  return ValidateOfflineLMConfig(*this, [mgr](const std::string &p) -> bool {
    return FileExists(mgr, p);
  });
}

#if __ANDROID_API__ >= 9
template bool OfflineLMConfig::Validate(AAssetManager *mgr) const;
#endif

#if __OHOS__
template bool OfflineLMConfig::Validate(NativeResourceManager *mgr) const;
#endif

std::string OfflineLMConfig::ToString() const {
  std::ostringstream os;

  os << "OfflineLMConfig(";
  os << "model=\"" << model << "\", ";
  os << "scale=" << scale << ", ";
  os << "lodr_scale=" << lodr_scale << ", ";
  os << "lodr_fst=\"" << lodr_fst << "\", ";
  os << "lodr_backoff_id=" << lodr_backoff_id << ")";

  return os.str();
}

}  // namespace sherpa_onnx
