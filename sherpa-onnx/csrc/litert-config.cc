// sherpa-onnx/csrc/litert-config.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/litert-config.h"

#include <sstream>
#include <string>

#include "sherpa-onnx/csrc/macros.h"

namespace sherpa_onnx {

void LiteRtConfig::Register(ParseOptions *po) {
  po->Register("litert-accelerator", &accelerator,
               "The hardware to run a LiteRT model on. Valid values: cpu, npu. "
               "Used only when provider is litert.");

  po->Register("litert-dispatch-dir", &dispatch_dir,
               "Directory containing the LiteRT dispatch library of the NPU "
               "vendor, e.g., libLiteRtDispatch_GoogleTensor.so. Used only "
               "when provider is litert and --litert-accelerator=npu.");
}

bool LiteRtConfig::Validate() const {
  if (accelerator != "cpu" && accelerator != "npu") {
    SHERPA_ONNX_LOGE("--litert-accelerator supports only cpu and npu. Given %s",
                     accelerator.c_str());
    return false;
  }

  // we don't check whether dispatch_dir exists since LiteRT can also find
  // the dispatch library by searching predefined paths

  return true;
}

std::string LiteRtConfig::ToString() const {
  std::ostringstream os;

  os << "LiteRtConfig(";
  os << "accelerator=\"" << accelerator << "\", ";
  os << "dispatch_dir=\"" << dispatch_dir << "\")";

  return os.str();
}

}  // namespace sherpa_onnx
