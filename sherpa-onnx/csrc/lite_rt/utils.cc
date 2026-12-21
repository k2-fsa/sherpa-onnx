// sherpa-onnx/csrc/lite_rt/utils.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/lite_rt/utils.h"

#include <algorithm>
#include <sstream>
#include <string>
#include <vector>

#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_options.h"
#include "sherpa-onnx/csrc/lite_rt/macros.h"

namespace sherpa_onnx {

LiteRtEnvironment CreateLiteRtEnvironment(const LiteRtConfig &config) {
  LiteRtEnvOption option;
  option.tag = kLiteRtEnvOptionTagDispatchLibraryDir;
  option.value.type = kLiteRtAnyTypeString;
  option.value.str_value = config.dispatch_dir.c_str();

  LiteRtEnvironment env = nullptr;
  SHERPA_ONNX_LITERT_CHECK(LiteRtCreateEnvironment(
      config.dispatch_dir.empty() ? 0 : 1, &option, &env));

  return env;
}

LiteRtCompiledModel CreateLiteRtCompiledModel(LiteRtEnvironment env,
                                              LiteRtModel model,
                                              const LiteRtConfig &config) {
  LiteRtOptions options = nullptr;
  SHERPA_ONNX_LITERT_CHECK(LiteRtCreateOptions(&options));

  SHERPA_ONNX_LITERT_CHECK(LiteRtSetOptionsHardwareAccelerators(
      options, config.accelerator == "npu" ? kLiteRtHwAcceleratorNpu
                                           : kLiteRtHwAcceleratorCpu));

  LiteRtCompiledModel compiled = nullptr;
  SHERPA_ONNX_LITERT_CHECK(
      LiteRtCreateCompiledModel(env, model, options, &compiled));

  LiteRtDestroyOptions(options);

  return compiled;
}

std::string ToString(const LiteRtRankedTensorType &type) {
  std::ostringstream os;

  os << "element_type=" << static_cast<int32_t>(type.element_type);
  os << ", shape=(";

  std::string sep;
  for (uint32_t i = 0; i != type.layout.rank; ++i) {
    os << sep << type.layout.dimensions[i];
    sep = ", ";
  }

  os << ")";

  return os.str();
}

LiteRtLockedBuffer::LiteRtLockedBuffer(LiteRtTensorBuffer buffer,
                                       LiteRtTensorBufferLockMode mode)
    : buffer_(buffer) {
  SHERPA_ONNX_LITERT_CHECK(LiteRtLockTensorBuffer(buffer_, &memory_, mode));
}

LiteRtLockedBuffer::~LiteRtLockedBuffer() { LiteRtUnlockTensorBuffer(buffer_); }

LiteRtSignatureRunner::LiteRtSignatureRunner(
    LiteRtEnvironment env, LiteRtModel model, LiteRtCompiledModel compiled,
    LiteRtParamIndex signature, const std::vector<std::string> &input_names,
    const std::vector<std::string> &output_names, const std::string &path)
    : compiled_(compiled), signature_(signature) {
  LiteRtSignature handle = nullptr;
  SHERPA_ONNX_LITERT_CHECK(LiteRtGetModelSignature(model, signature, &handle));

  inputs_ = InitPorts(env, handle, true, input_names, path);
  outputs_ = InitPorts(env, handle, false, output_names, path);

  input_buffers_ = Buffers(inputs_);
  output_buffers_ = Buffers(outputs_);
}

LiteRtSignatureRunner::~LiteRtSignatureRunner() {
  for (const auto *ports : {&inputs_, &outputs_}) {
    for (const auto &port : *ports) {
      LiteRtDestroyTensorBuffer(port.buffer);
    }
  }
}

void LiteRtSignatureRunner::Run() {
  SHERPA_ONNX_LITERT_CHECK(LiteRtRunCompiledModel(
      compiled_, signature_, input_buffers_.size(), input_buffers_.data(),
      output_buffers_.size(), output_buffers_.data()));
}

std::vector<LiteRtSignatureRunner::Port> LiteRtSignatureRunner::InitPorts(
    LiteRtEnvironment env, LiteRtSignature signature, bool is_input,
    const std::vector<std::string> &names, const std::string &path) const {
  const char *kind = is_input ? "inputs" : "outputs";

  LiteRtParamIndex n = 0;
  SHERPA_ONNX_LITERT_CHECK(is_input
                               ? LiteRtGetNumSignatureInputs(signature, &n)
                               : LiteRtGetNumSignatureOutputs(signature, &n));

  if (n != names.size()) {
    SHERPA_ONNX_LOGE("Expected %d %s in %s. Given: %d",
                     static_cast<int32_t>(names.size()), kind, path.c_str(),
                     static_cast<int32_t>(n));
    SHERPA_ONNX_EXIT(-1);
  }

  std::vector<Port> ports(n);
  std::vector<bool> found(n, false);

  for (LiteRtParamIndex i = 0; i != n; ++i) {
    const char *name = nullptr;
    LiteRtTensor tensor = nullptr;
    LiteRtTensorBufferRequirements requirements = nullptr;

    if (is_input) {
      SHERPA_ONNX_LITERT_CHECK(
          LiteRtGetSignatureInputName(signature, i, &name));

      SHERPA_ONNX_LITERT_CHECK(
          LiteRtGetSignatureInputTensorByIndex(signature, i, &tensor));

      SHERPA_ONNX_LITERT_CHECK(LiteRtGetCompiledModelInputBufferRequirements(
          compiled_, signature_, i, &requirements));
    } else {
      SHERPA_ONNX_LITERT_CHECK(
          LiteRtGetSignatureOutputName(signature, i, &name));

      SHERPA_ONNX_LITERT_CHECK(
          LiteRtGetSignatureOutputTensorByIndex(signature, i, &tensor));

      SHERPA_ONNX_LITERT_CHECK(LiteRtGetCompiledModelOutputBufferRequirements(
          compiled_, signature_, i, &requirements));
    }

    auto it = std::find(names.begin(), names.end(), name);
    if (it == names.end() || found[it - names.begin()]) {
      SHERPA_ONNX_LOGE("Unexpected name '%s' in the %s of %s", name, kind,
                       path.c_str());
      SHERPA_ONNX_EXIT(-1);
    }

    found[it - names.begin()] = true;

    Port &port = ports[it - names.begin()];
    port.index = i;

    SHERPA_ONNX_LITERT_CHECK(LiteRtGetRankedTensorType(tensor, &port.type));

    if (port.type.layout.has_strides) {
      SHERPA_ONNX_LOGE("Tensors with strides are not supported: '%s' in %s",
                       name, path.c_str());
      SHERPA_ONNX_EXIT(-1);
    }

    SHERPA_ONNX_LITERT_CHECK(LiteRtCreateManagedTensorBufferFromRequirements(
        env, &port.type, requirements, &port.buffer));
  }

  return ports;
}

std::vector<LiteRtTensorBuffer> LiteRtSignatureRunner::Buffers(
    const std::vector<Port> &ports) {
  std::vector<LiteRtTensorBuffer> ans(ports.size());

  for (const auto &port : ports) {
    ans[port.index] = port.buffer;
  }

  return ans;
}

}  // namespace sherpa_onnx
