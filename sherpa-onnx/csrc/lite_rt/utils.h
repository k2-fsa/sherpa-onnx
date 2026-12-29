// sherpa-onnx/csrc/lite_rt/utils.h
//
// Copyright (c)  2026  graehl

#ifndef SHERPA_ONNX_CSRC_LITE_RT_UTILS_H_
#define SHERPA_ONNX_CSRC_LITE_RT_UTILS_H_

#include <string>
#include <vector>

#include "litert/c/litert_common.h"
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
#include "sherpa-onnx/csrc/litert-config.h"

// Helpers shared by the models that are run by LiteRT.

namespace sherpa_onnx {

// The returned environment is freed with LiteRtDestroyEnvironment().
LiteRtEnvironment CreateLiteRtEnvironment(const LiteRtConfig &config);

// Compile `model` for the accelerator selected by `config`.
//
// The returned model is freed with LiteRtDestroyCompiledModel().
LiteRtCompiledModel CreateLiteRtCompiledModel(LiteRtEnvironment env,
                                              LiteRtModel model,
                                              const LiteRtConfig &config);

std::string ToString(const LiteRtRankedTensorType &type);

// Lock a tensor buffer for the lifetime of the object.
class LiteRtLockedBuffer {
 public:
  LiteRtLockedBuffer(LiteRtTensorBuffer buffer,
                     LiteRtTensorBufferLockMode mode);
  ~LiteRtLockedBuffer();

  LiteRtLockedBuffer(const LiteRtLockedBuffer &) = delete;
  LiteRtLockedBuffer &operator=(const LiteRtLockedBuffer &) = delete;

  template <typename T>
  T *As() const {
    return static_cast<T *>(memory_);
  }

 private:
  LiteRtTensorBuffer buffer_;
  void *memory_ = nullptr;
};

// It runs one signature of a compiled model with buffers that it owns.
//
// Inputs and outputs are addressed by their position in `input_names` and
// `output_names`, whatever their order in the .tflite file.
class LiteRtSignatureRunner {
 public:
  // It exits the program if the signature's inputs are not exactly
  // `input_names` or its outputs are not exactly `output_names`.
  //
  // @param path  Filename of the model. Used only in error messages.
  LiteRtSignatureRunner(LiteRtEnvironment env, LiteRtModel model,
                        LiteRtCompiledModel compiled,
                        LiteRtParamIndex signature,
                        const std::vector<std::string> &input_names,
                        const std::vector<std::string> &output_names,
                        const std::string &path);
  ~LiteRtSignatureRunner();

  LiteRtSignatureRunner(const LiteRtSignatureRunner &) = delete;
  LiteRtSignatureRunner &operator=(const LiteRtSignatureRunner &) = delete;

  const LiteRtRankedTensorType &InputType(int32_t i) const {
    return inputs_[i].type;
  }

  const LiteRtRankedTensorType &OutputType(int32_t i) const {
    return outputs_[i].type;
  }

  LiteRtTensorBuffer Input(int32_t i) const { return inputs_[i].buffer; }

  LiteRtTensorBuffer Output(int32_t i) const { return outputs_[i].buffer; }

  // Write the inputs before calling it and read the outputs after it.
  void Run();

 private:
  struct Port {
    LiteRtTensorBuffer buffer = nullptr;
    LiteRtRankedTensorType type;

    // position in the signature
    LiteRtParamIndex index = 0;
  };

  std::vector<Port> InitPorts(LiteRtEnvironment env, LiteRtSignature signature,
                              bool is_input,
                              const std::vector<std::string> &names,
                              const std::string &path) const;

  // Return the buffers of ports in the order of the signature
  static std::vector<LiteRtTensorBuffer> Buffers(
      const std::vector<Port> &ports);

 private:
  LiteRtCompiledModel compiled_;
  LiteRtParamIndex signature_;

  // in the order of input_names
  std::vector<Port> inputs_;

  // in the order of output_names
  std::vector<Port> outputs_;

  // in the order of the signature
  std::vector<LiteRtTensorBuffer> input_buffers_;
  std::vector<LiteRtTensorBuffer> output_buffers_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_LITE_RT_UTILS_H_
