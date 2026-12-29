// sherpa-onnx/csrc/litert-config.h
//
// Copyright (c)  2026  graehl

#ifndef SHERPA_ONNX_CSRC_LITERT_CONFIG_H_
#define SHERPA_ONNX_CSRC_LITERT_CONFIG_H_

#include <string>

#include "sherpa-onnx/csrc/parse-options.h"

namespace sherpa_onnx {

// Options for models run by LiteRT, i.e., with --provider=litert.
// They are shared by all LiteRT models.
struct LiteRtConfig {
  // The hardware LiteRT runs the model on.
  //
  // Valid values:
  //  - cpu. Run a portable .tflite model with LiteRT's CPU kernels.
  //  - npu. Run a .tflite model compiled ahead of time for the NPU of
  //    the device, e.g., the TPU of a Google Tensor chip.
  std::string accelerator = "cpu";

  // Directory containing the dispatch library of the NPU vendor, e.g.,
  // libLiteRtDispatch_GoogleTensor.so
  //
  // Used only when accelerator is npu.
  std::string dispatch_dir;

  std::string ToString() const;

  void Register(ParseOptions *po);

  bool Validate() const;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_LITERT_CONFIG_H_
