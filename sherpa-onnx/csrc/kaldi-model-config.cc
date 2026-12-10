// sherpa-onnx/csrc/kaldi-model-config.cc
//
// Copyright (c)  2026  Xiaomi Corporation
#include "sherpa-onnx/csrc/kaldi-model-config.h"

#include <sstream>
#include <string>

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"

namespace sherpa_onnx {

void KaldiModelConfig::Register(ParseOptions *po) {
  po->Register("kaldi-model-dir", &model_dir,
               "Path to an exported kaldi nnet3 model directory (the layout "
               "produced by scripts/vosk): am/final.onnx [+ final.int8.onnx], "
               "am/transition_model.mdl, conf/model.conf, conf/mfcc.conf, "
               "ivector/, graph/.");
}

bool KaldiModelConfig::Validate() const {
  if (model_dir.empty()) {
    SHERPA_ONNX_LOGE("Please provide --kaldi-model-dir");
    return false;
  }

  if (!FileExists(model_dir + "/am/final.onnx") &&
      !FileExists(model_dir + "/am/final.int8.onnx")) {
    SHERPA_ONNX_LOGE(
        "Neither '%s/am/final.onnx' nor '%s/am/final.int8.onnx' "
        "exists",
        model_dir.c_str(), model_dir.c_str());
    return false;
  }

  const char *required[] = {
      "/am/transition_model.mdl",   "/ivector/final.ie",
      "/ivector/final.dubm",        "/ivector/final.mat",
      "/ivector/global_cmvn.stats",
  };
  for (const char *f : required) {
    if (!FileExists(model_dir + f)) {
      SHERPA_ONNX_LOGE("'%s%s' does not exist", model_dir.c_str(), f);
      return false;
    }
  }

  if (!FileExists(model_dir + "/graph/HCLG.fst")) {
    const char *lgraph[] = {"/graph/HCLr.fst", "/graph/Gr.fst",
                            "/graph/disambig_tid.int"};
    for (const char *f : lgraph) {
      if (!FileExists(model_dir + f)) {
        SHERPA_ONNX_LOGE(
            "'%s/graph/HCLG.fst' does not exist, and neither does '%s%s' "
            "(needed for HCLr.fst + Gr.fst graphs)",
            model_dir.c_str(), model_dir.c_str(), f);
        return false;
      }
    }
  }

  return true;
}

std::string KaldiModelConfig::ToString() const {
  std::ostringstream os;
  os << "KaldiModelConfig(";
  os << "model_dir=\"" << model_dir << "\"";
  os << ")";
  return os.str();
}

}  // namespace sherpa_onnx
