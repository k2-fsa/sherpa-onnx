// sherpa-onnx/csrc/session.h
//
// Copyright (c)  2023  Xiaomi Corporation

#ifndef SHERPA_ONNX_CSRC_SESSION_H_
#define SHERPA_ONNX_CSRC_SESSION_H_

#include <cstdint>
#include <string>
#include <unordered_map>

#include "onnxruntime_cxx_api.h"  // NOLINT
#include "sherpa-onnx/csrc/offline-lm-config.h"
#include "sherpa-onnx/csrc/online-lm-config.h"
#include "sherpa-onnx/csrc/online-model-config.h"

namespace sherpa_onnx {

// The CUDA EP was successfully appended to the session options. This does not
// imply that every node in a subsequently loaded model will execute on CUDA.
struct CudaProviderInfo {
  bool enabled = false;
  int32_t device_id = 0;  // Only meaningful when enabled is true.
};

// Build the key/value pairs forwarded to the CUDA execution provider via
// OrtApi::UpdateCUDAProviderOptions, e.g., gpu_mem_limit or
// arena_extend_strategy. Keys in |config| take precedence; |device_id| and
// |cudnn_conv_algo_search| supply defaults only when the corresponding keys
// are absent. "DEBUG" is consumed by the config-file parser and dropped here.
// Exposed for testing.
std::unordered_map<std::string, std::string> BuildCudaProviderOptions(
    std::unordered_map<std::string, std::string> config, int32_t device_id,
    OrtCudnnConvAlgoSearch cudnn_conv_algo_search);

// Read the device from the final CUDA options. Reject invalid/negative IDs
// without changing *device_id. Exposed for testing.
bool GetCudaDeviceId(
    const std::unordered_map<std::string, std::string> &options,
    int32_t *device_id);

// Caps num_threads at the number of CPUs this process may use
// (see GetCpuLimit() and CapThreadsToCpuLimit()). num_threads <= 0 becomes
// that limit only when the process is constrained, i.e., the limit is below
// the number of CPUs online on the host; otherwise it is left unchanged so
// that ONNX Runtime keeps its default. Logs when it lowers a positive value
// and the (num_threads, limit) pair differs from the last one logged.
int32_t CapNumThreads(int32_t num_threads);

// Session options for a throwaway session that only reads model metadata,
// e.g., to detect the model type. Uses 1 intra-op and 1 inter-op thread so
// the probe does not start a thread pool sized from the host's cores.
Ort::SessionOptions GetProbeSessionOptions();
// Build the key/value pairs forwarded to the CoreML execution provider via
// Ort::SessionOptions::AppendExecutionProvider("CoreML", ...), e.g.,
// ModelFormat=MLProgram, MLComputeUnits=ALL or
// ModelCacheDirectory=/path/to/cache. "DEBUG" is consumed by the config-file
// parser and dropped here. An empty result means the default CoreML options.
// Exposed for testing.
std::unordered_map<std::string, std::string> BuildCoreMLProviderOptions(
    std::unordered_map<std::string, std::string> config);

// Convert the NNAPI_FLAG_USE_FP16, NNAPI_FLAG_USE_NCHW, NNAPI_FLAG_CPU_DISABLED
// and NNAPI_FLAG_CPU_ONLY keys (0, 1, true or false) to the flags argument of
// OrtSessionOptionsAppendExecutionProvider_Nnapi. "DEBUG" is ignored. Return
// false and leave *flags unchanged for any other key or value, or if both
// NNAPI_FLAG_CPU_DISABLED and NNAPI_FLAG_CPU_ONLY are set.
// Exposed for testing.
bool BuildNnapiFlags(const std::unordered_map<std::string, std::string> &config,
                     uint32_t *flags);

// Check the keys for the XNNPACK execution provider and copy them to *options.
// The only key is intra_op_num_threads, a number >= 0 (0 uses the intra-op
// thread count of the session). "DEBUG" is ignored. Return false and leave *options
// unchanged for any other key or value.
// Exposed for testing.
bool BuildXnnpackProviderOptions(
    const std::unordered_map<std::string, std::string> &config,
    std::unordered_map<std::string, std::string> *options);

Ort::SessionOptions GetSessionOptionsImpl(
    int32_t num_threads, const std::string &provider_str,
    const ProviderConfig *provider_config = nullptr);

Ort::SessionOptions GetSessionOptionsImpl(
    int32_t num_threads, const std::string &provider_str,
    const ProviderConfig *provider_config,
    CudaProviderInfo *cuda_provider_info);

Ort::SessionOptions GetSessionOptions(const OfflineLMConfig &config);
Ort::SessionOptions GetSessionOptions(const OnlineLMConfig &config);

Ort::SessionOptions GetSessionOptions(const OnlineModelConfig &config);

Ort::SessionOptions GetSessionOptions(const OnlineModelConfig &config,
                                      const std::string &model_type);

Ort::SessionOptions GetSessionOptions(int32_t num_threads,
                                      const std::string &provider_str);

template <typename T>
Ort::SessionOptions GetSessionOptions(const T &config) {
  return GetSessionOptionsImpl(config.num_threads, config.provider);
}

template <typename T>
Ort::SessionOptions GetSessionOptions(const T &config,
                                     CudaProviderInfo *cuda_provider_info) {
  return GetSessionOptionsImpl(config.num_threads, config.provider, nullptr,
                               cuda_provider_info);
}

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_SESSION_H_
