// sherpa-onnx/csrc/session.cc
//
// Copyright (c)  2023  Xiaomi Corporation

#include "sherpa-onnx/csrc/session.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>  // NOLINT
#include <unordered_map>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/cpu-limit.h"
#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/provider.h"
#include "sherpa-onnx/csrc/text-utils.h"
#if defined(__APPLE__) && (ORT_API_VERSION >= 15) && \
    !defined(SHERPA_ONNX_DISABLE_COREML)
#include "coreml_provider_factory.h"  // NOLINT
#endif

#if defined(__ANDROID__)
#include <android/api-level.h>

// The static onnxruntime packages for Android ship no nnapi_provider_factory.h
#if defined(__has_include)
#if __has_include("nnapi_provider_factory.h")
#include "nnapi_provider_factory.h"  // NOLINT
#define SHERPA_ONNX_HAS_NNAPI_FACTORY 1
#endif
#endif
#endif

#if defined(_WIN32) && SHERPA_ONNX_ENABLE_DIRECTML == 1
#include "dml_provider_factory.h"  // NOLINT
#endif

#if defined(SHERPA_ONNX_ENABLE_SPACEMIT)
#include "spacemit_ort_env.h"  // NOLINT
#endif

namespace sherpa_onnx {

static void OrtStatusFailure(OrtStatus *status, const char *s) {
  const auto &api = Ort::GetApi();
  const char *msg = api.GetErrorMessage(status);
  SHERPA_ONNX_LOGE(
      "Failed to enable TensorRT : %s."
      "Available providers: %s. Fallback to cuda",
      msg, s);
  api.ReleaseStatus(status);
}

static void ParseConfigFile(
    const std::string &config_path,
    std::unordered_map<std::string, std::string> &config) {
  // The config file should be in the format of key=value per line, e.g.,
  // GraphOptimizationLevel=0 or GraphOptimizationLevel = 0
  // LogSeverityLevel=1
  // ProfilingFilePrefix=profile
  // For spacemit, the config file can contain the following
  // SPACEMIT_EP_USE_GLOBAL_INTRA_THREAD=1
  // ... and so on.
  // Keys prefixed with "SessionConfig." are forwarded (prefix stripped) to
  // Ort::SessionOptions::AddConfigEntry, e.g.,
  // SessionConfig.mlas.disable_kleidiai=1
  // Remaining keys are forwarded as provider options for providers that
  // accept them, e.g., for cuda:
  //   gpu_mem_limit=2147483648
  //   arena_extend_strategy=kSameAsRequested
  //   do_copy_in_default_stream=1
  // and for coreml (see
  // https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html):
  //   ModelFormat=MLProgram
  //   MLComputeUnits=ALL
  //   ModelCacheDirectory=/path/to/coreml-cache
  // and for nnapi (flags of nnapi_provider_factory.h, 1 sets a flag; see
  // https://onnxruntime.ai/docs/execution-providers/NNAPI-ExecutionProvider.html):
  //   NNAPI_FLAG_USE_FP16=1
  //   NNAPI_FLAG_CPU_DISABLED=1
  // and for xnnpack (see
  // https://onnxruntime.ai/docs/execution-providers/Xnnpack-ExecutionProvider.html):
  //   intra_op_num_threads=2
  // # is treated as comment. Empty lines are ignored. The legacy key:value
  // format is still supported for backward compatibility.
  // additionally, DEBUG=1 can be set to print all configs read from the file.

  auto is = OpenInputFile(config_path);
  if (!is.is_open()) {
    SHERPA_ONNX_LOGE("Failed to open provider config file: %s",
                     config_path.c_str());
    SHERPA_ONNX_EXIT(-1);
  }

  std::string line;
  int32_t line_num = 0;
  while (std::getline(is, line)) {
    ++line_num;
    line = Trim(line);
    if (line.empty() || line[0] == '#') {
      continue;
    }

    auto sep_pos = line.find('=');
    if (sep_pos == std::string::npos) {
      SHERPA_ONNX_LOGE("Ignore invalid provider config line %d in %s: %s",
                       line_num, config_path.c_str(), line.c_str());
      continue;
    }

    std::string key = Trim(line.substr(0, sep_pos));
    std::string value = Trim(line.substr(sep_pos + 1));

    if (key.empty()) {
      SHERPA_ONNX_LOGE("Ignore provider config line %d with empty key in %s",
                       line_num, config_path.c_str());
      continue;
    }

    config[std::move(key)] = std::move(value);
  }
}

static void SplitProviderAndConfig(
    const std::string &s, std::string &provider_str,
    std::unordered_map<std::string, std::string> &config) {
  // provider string format: provider_name[:config_path], e.g.,
  // tensorrt:trt_config.config or spacemit:spacemit_config.config or cpu. The
  // config file is optional. If it is not provided, default config will be
  // used.
  provider_str = Trim(s);
  config.clear();

  auto pos = provider_str.find(':');
  if (pos == std::string::npos) {
    return;
  }

  std::string config_path = Trim(provider_str.substr(pos + 1));
  provider_str = Trim(provider_str.substr(0, pos));

  if (config_path.empty()) {
    SHERPA_ONNX_LOGE("Provider config path is empty: %s", s.c_str());
    SHERPA_ONNX_EXIT(-1);
  }

  ParseConfigFile(config_path, config);

  if (config.find("DEBUG") != config.end()) {
    auto config_debug = ToIntOrDefault(config["DEBUG"], 0) == 1;
    if (config_debug) {
      SHERPA_ONNX_LOGE("Provider string: %s. Config path: %s",
                       provider_str.c_str(), config_path.c_str());
      for (const auto &kv : config) {
        SHERPA_ONNX_LOGE("Provider config: %s=%s", kv.first.c_str(),
                         kv.second.c_str());
      }
    }
  }
}

static const char *CudnnConvAlgoSearchToString(OrtCudnnConvAlgoSearch search) {
  switch (search) {
    case OrtCudnnConvAlgoSearchExhaustive:
      return "EXHAUSTIVE";
    case OrtCudnnConvAlgoSearchHeuristic:
      return "HEURISTIC";
    case OrtCudnnConvAlgoSearchDefault:
      return "DEFAULT";
    default:
      return "HEURISTIC";
  }
}

std::unordered_map<std::string, std::string> BuildCudaProviderOptions(
    std::unordered_map<std::string, std::string> config, int32_t device_id,
    OrtCudnnConvAlgoSearch cudnn_conv_algo_search) {
  config.erase("DEBUG");
  // emplace() does not overwrite existing keys, so entries from the config
  // file win over the defaults below.
  config.emplace("device_id", std::to_string(device_id));
  config.emplace("cudnn_conv_algo_search",
                 CudnnConvAlgoSearchToString(cudnn_conv_algo_search));
  return config;
}

bool GetCudaDeviceId(
    const std::unordered_map<std::string, std::string> &options,
    int32_t *device_id) {
  auto it = options.find("device_id");
  int32_t parsed_device_id = 0;
  if (it == options.end() ||
      it->second.find('\0') != std::string::npos ||
      !ConvertStringToInteger(it->second, &parsed_device_id) ||
      parsed_device_id < 0) {
    return false;
  }
  *device_id = parsed_device_id;
  return true;
}

std::unordered_map<std::string, std::string> BuildCoreMLProviderOptions(
    std::unordered_map<std::string, std::string> config) {
  config.erase("DEBUG");
  return config;
}

bool BuildNnapiFlags(const std::unordered_map<std::string, std::string> &config,
                     uint32_t *flags) {
  // Values of NNAPI_FLAG_* in nnapi_provider_factory.h, which is not available
  // on every platform.
  static constexpr uint32_t kUseFp16 = 0x001;
  static constexpr uint32_t kUseNchw = 0x002;
  static constexpr uint32_t kCpuDisabled = 0x004;
  static constexpr uint32_t kCpuOnly = 0x008;
#if defined(SHERPA_ONNX_HAS_NNAPI_FACTORY)
  static_assert(kUseFp16 == NNAPI_FLAG_USE_FP16, "");
  static_assert(kUseNchw == NNAPI_FLAG_USE_NCHW, "");
  static_assert(kCpuDisabled == NNAPI_FLAG_CPU_DISABLED, "");
  static_assert(kCpuOnly == NNAPI_FLAG_CPU_ONLY, "");
#endif

  uint32_t result = 0;
  for (const auto &kv : config) {
    if (kv.first == "DEBUG") {
      continue;
    }

    uint32_t bit = 0;
    if (kv.first == "NNAPI_FLAG_USE_FP16") {
      bit = kUseFp16;
    } else if (kv.first == "NNAPI_FLAG_USE_NCHW") {
      bit = kUseNchw;
    } else if (kv.first == "NNAPI_FLAG_CPU_DISABLED") {
      bit = kCpuDisabled;
    } else if (kv.first == "NNAPI_FLAG_CPU_ONLY") {
      bit = kCpuOnly;
    } else {
      SHERPA_ONNX_LOGE("Unknown NNAPI option: %s", kv.first.c_str());
      return false;
    }

    if (kv.second == "1" || kv.second == "true") {
      result |= bit;
    } else if (kv.second != "0" && kv.second != "false") {
      SHERPA_ONNX_LOGE("Invalid value '%s' for NNAPI option %s. Use 0, 1, "
                       "true or false",
                       kv.second.c_str(), kv.first.c_str());
      return false;
    }
  }

  // onnxruntime rejects this combination only when the session is created
  if ((result & kCpuDisabled) && (result & kCpuOnly)) {
    SHERPA_ONNX_LOGE(
        "NNAPI_FLAG_CPU_DISABLED and NNAPI_FLAG_CPU_ONLY cannot both be set");
    return false;
  }

  *flags = result;
  return true;
}

bool BuildXnnpackProviderOptions(
    const std::unordered_map<std::string, std::string> &config,
    std::unordered_map<std::string, std::string> *options) {
  std::unordered_map<std::string, std::string> result;
  for (const auto &kv : config) {
    if (kv.first == "DEBUG") {
      continue;
    }

    if (kv.first != "intra_op_num_threads") {
      SHERPA_ONNX_LOGE("Unknown XNNPACK option: %s", kv.first.c_str());
      return false;
    }

    // onnxruntime reads the value with std::stoi, which also accepts "2abc"
    // and negative numbers. At most 9 digits, so that it fits in an int.
    const std::string &value = kv.second;
    if (value.empty() || value.size() > 9 ||
        value.find_first_not_of("0123456789") != std::string::npos) {
      SHERPA_ONNX_LOGE(
          "Invalid value '%s' for XNNPACK option %s. Use a number >= 0",
          value.c_str(), kv.first.c_str());
      return false;
    }

    result[kv.first] = value;
  }

  *options = std::move(result);
  return true;
}

#if defined(__APPLE__) && (ORT_API_VERSION >= 15) && \
    !defined(SHERPA_ONNX_DISABLE_COREML)
// Appends the CoreML EP. On failure the session runs on cpu.
static void AppendCoreMLProvider(
    Ort::SessionOptions *sess_opts,
    const std::unordered_map<std::string, std::string> &provider_options,
    const std::string &available_providers) {
#if ORT_API_VERSION >= 21
  if (!provider_options.empty()) {
    // Remaining keys from the config file are forwarded verbatim to the
    // CoreML EP, e.g., ModelFormat, MLComputeUnits, ModelCacheDirectory. See
    // https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html
    // An unknown key or value makes onnxruntime throw.
    try {
      sess_opts->AppendExecutionProvider("CoreML", provider_options);
      return;
    } catch (const Ort::Exception &e) {
      SHERPA_ONNX_LOGE(
          "Failed to enable CoreML: %s. Available providers: %s. Fallback to "
          "cpu",
          e.what(), available_providers.c_str());
      return;
    }
  }
#else
  if (!provider_options.empty()) {
    SHERPA_ONNX_LOGE(
        "CoreML provider options require onnxruntime >= 1.21. Current API "
        "version: %d. Use the default CoreML options",
        static_cast<int32_t>(ORT_API_VERSION));
  }
#endif

  uint32_t coreml_flags = 0;
  OrtStatus *status =
      OrtSessionOptionsAppendExecutionProvider_CoreML(*sess_opts, coreml_flags);
  if (status) {
    const auto &api = Ort::GetApi();
    const char *msg = api.GetErrorMessage(status);
    SHERPA_ONNX_LOGE(
        "Failed to enable CoreML: %s. Available providers: %s. Fallback to cpu",
        msg, available_providers.c_str());
    api.ReleaseStatus(status);
  }
}
#endif

#if ORT_API_VERSION >= 12
static bool AppendCudaProviderV2(
    Ort::SessionOptions *sess_opts,
    const std::unordered_map<std::string, std::string> &provider_options,
    const std::string &available_providers) {
  std::vector<const char *> option_keys;
  std::vector<const char *> option_values;
  option_keys.reserve(provider_options.size());
  option_values.reserve(provider_options.size());
  for (const auto &kv : provider_options) {
    option_keys.push_back(kv.first.c_str());
    option_values.push_back(kv.second.c_str());
  }

  const auto &api = Ort::GetApi();
  OrtCUDAProviderOptionsV2 *cuda_options = nullptr;
  OrtStatus *status = api.CreateCUDAProviderOptions(&cuda_options);
  if (status == nullptr) {
    status =
        api.UpdateCUDAProviderOptions(cuda_options, option_keys.data(),
                                      option_values.data(), option_keys.size());
  }
  if (status == nullptr) {
    status = api.SessionOptionsAppendExecutionProvider_CUDA_V2(*sess_opts,
                                                               cuda_options);
  }

  const bool success = status == nullptr;
  if (status != nullptr) {
    const char *msg = api.GetErrorMessage(status);
    SHERPA_ONNX_LOGE(
        "Failed to enable CUDA: %s. Available providers: %s. Fallback to cpu",
        msg, available_providers.c_str());
    api.ReleaseStatus(status);
  }
  if (cuda_options != nullptr) {
    api.ReleaseCUDAProviderOptions(cuda_options);
  }
  return success;
}
#endif

int32_t CapNumThreads(int32_t num_threads) {
  int32_t cpu_limit = GetCpuLimit();
  int32_t host_cpus = static_cast<int32_t>(std::thread::hardware_concurrency());
  int32_t capped = CapThreadsToCpuLimit(num_threads, cpu_limit, host_cpus);
  if (cpu_limit <= 0 || num_threads <= 0 || num_threads <= cpu_limit) {
    return capped;
  }

  // Log once per distinct (num_threads, cpu_limit) pair.
  static std::atomic<int64_t> last_logged{-1};
  int64_t key = (static_cast<int64_t>(num_threads) << 32) |
                static_cast<uint32_t>(cpu_limit);
  if (last_logged.exchange(key) != key) {
    SHERPA_ONNX_LOGE(
        "num_threads %d is larger than the %d CPU(s) this process may use "
        "(CPU affinity / cgroup quota). Use %d instead.",
        num_threads, cpu_limit, cpu_limit);
  }
  return capped;
}

Ort::SessionOptions GetProbeSessionOptions() {
  Ort::SessionOptions sess_opts;
  sess_opts.SetIntraOpNumThreads(1);
  sess_opts.SetInterOpNumThreads(1);
  return sess_opts;
}

Ort::SessionOptions GetSessionOptionsImpl(
    int32_t num_threads, const std::string &provider_str,
    const ProviderConfig *provider_config /*= nullptr*/) {
  return GetSessionOptionsImpl(num_threads, provider_str, provider_config,
                               nullptr);
}

Ort::SessionOptions GetSessionOptionsImpl(
    int32_t num_threads, const std::string &provider_str,
    const ProviderConfig *provider_config,
    CudaProviderInfo *cuda_provider_info) {
  if (cuda_provider_info != nullptr) {
    *cuda_provider_info = {};
  }
  std::unordered_map<std::string, std::string> config;
  std::string new_provider_str;

  SplitProviderAndConfig(provider_str, new_provider_str, config);

  Provider p = StringToProvider(new_provider_str);

  num_threads = CapNumThreads(num_threads);

  Ort::SessionOptions sess_opts;
  sess_opts.SetIntraOpNumThreads(num_threads);

  sess_opts.SetInterOpNumThreads(num_threads);

  std::vector<std::string> available_providers = Ort::GetAvailableProviders();
  std::ostringstream os;
  for (const auto &ep : available_providers) {
    os << ep << ", ";
  }

  // Other possible options
  bool has_graph_optimization_level =
      config.find("GraphOptimizationLevel") != config.end();
  if (has_graph_optimization_level) {
    int32_t graph_optimization_level = ToIntOrDefault(
        config["GraphOptimizationLevel"],
        static_cast<int32_t>(GraphOptimizationLevel::ORT_ENABLE_ALL));
    sess_opts.SetGraphOptimizationLevel(
        static_cast<GraphOptimizationLevel>(graph_optimization_level));
    config.erase("GraphOptimizationLevel");
  }

  if (config.find("LogSeverityLevel") != config.end()) {
    int32_t log_severity_level = ToIntOrDefault(
        config["LogSeverityLevel"],
        static_cast<int32_t>(OrtLoggingLevel::ORT_LOGGING_LEVEL_WARNING));
    sess_opts.SetLogSeverityLevel(
        static_cast<OrtLoggingLevel>(log_severity_level));
    config.erase("LogSeverityLevel");
  }

  if (config.find("ProfilingFilePrefix") != config.end()) {
    sess_opts.EnableProfiling(
        SHERPA_ONNX_TO_ORT_PATH(config["ProfilingFilePrefix"]));
    config.erase("ProfilingFilePrefix");
  }

  if (config.find("EnableMemPattern") != config.end()) {
    int32_t enable_mem_pattern = ToIntOrDefault(config["EnableMemPattern"], 1);
    if (enable_mem_pattern == 0) {
      sess_opts.DisableMemPattern();
    }
    config.erase("EnableMemPattern");
  }

  if (config.find("EnableCpuMemArena") != config.end()) {
    int32_t enable_cpu_mem_arena =
        ToIntOrDefault(config["EnableCpuMemArena"], 1);
    if (enable_cpu_mem_arena == 0) {
      sess_opts.DisableCpuMemArena();
    }
    config.erase("EnableCpuMemArena");
  }

  // Keys prefixed with "SessionConfig." are forwarded verbatim (prefix
  // stripped) to Ort::SessionOptions::AddConfigEntry, e.g.,
  //   SessionConfig.mlas.disable_kleidiai=1
  // becomes AddConfigEntry("mlas.disable_kleidiai", "1"). This exposes
  // onnxruntime session configuration entries
  // (see onnxruntime_session_options_config_keys.h) without requiring a
  // dedicated sherpa-onnx option for each of them. Only this explicit
  // namespace is forwarded, so provider-specific and other un-prefixed keys
  // retain their current behavior.
  {
    static constexpr const char kSessionConfigPrefix[] = "SessionConfig.";
    static constexpr size_t kSessionConfigPrefixLen =
        sizeof(kSessionConfigPrefix) - 1;
    for (auto it = config.begin(); it != config.end();) {
      if (it->first.compare(0, kSessionConfigPrefixLen, kSessionConfigPrefix) ==
          0) {
        std::string key = it->first.substr(kSessionConfigPrefixLen);
        if (key.empty()) {
          SHERPA_ONNX_LOGE("Ignore empty session config key: %s",
                           it->first.c_str());
        } else {
          sess_opts.AddConfigEntry(key.c_str(), it->second.c_str());
        }
        it = config.erase(it);
      } else {
        ++it;
      }
    }
  }

  // If you want to speed up initialization, please uncomment the following line
  // sess_opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);

  switch (p) {
    case Provider::kCPU:
      break;  // nothing to do for the CPU provider
    case Provider::kXnnpack: {
#if ORT_API_VERSION >= 12
      if (std::find(available_providers.begin(), available_providers.end(),
                    "XnnpackExecutionProvider") != available_providers.end()) {
        // See
        // https://onnxruntime.ai/docs/execution-providers/Xnnpack-ExecutionProvider.html
        std::unordered_map<std::string, std::string> xnnpack_options;
        if (!BuildXnnpackProviderOptions(config, &xnnpack_options)) {
          SHERPA_ONNX_LOGE("Invalid XNNPACK options. Fallback to cpu!");
          break;
        }

        try {
          sess_opts.AppendExecutionProvider("XNNPACK", xnnpack_options);
        } catch (const Ort::Exception &e) {
          SHERPA_ONNX_LOGE(
              "Failed to enable XNNPACK: %s. Available providers: %s. "
              "Fallback to cpu",
              e.what(), os.str().c_str());
        }
      } else {
        SHERPA_ONNX_LOGE("Available providers: %s. Fallback to cpu!",
                         os.str().c_str());
      }
#else
      SHERPA_ONNX_LOGE(
          "Does not support xnnpack for onnxruntime: %d. Fallback to cpu!",
          static_cast<int32_t>(ORT_API_VERSION));
#endif
      break;
    }
    case Provider::kTRT: {
      if (provider_config == nullptr) {
        SHERPA_ONNX_LOGE(
            "Tensorrt support for Online models only,"
            "Must be extended for offline and others");
        SHERPA_ONNX_EXIT(1);
      }
      auto trt_config = provider_config->trt_config;
      struct TrtPairs {
        const char *op_keys;
        const char *op_values;
      };

      auto device_id = std::to_string(provider_config->device);
      auto trt_max_workspace_size =
          std::to_string(trt_config.trt_max_workspace_size);
      auto trt_max_partition_iterations =
          std::to_string(trt_config.trt_max_partition_iterations);
      auto trt_min_subgraph_size =
          std::to_string(trt_config.trt_min_subgraph_size);
      auto trt_fp16_enable = std::to_string(trt_config.trt_fp16_enable);
      auto trt_detailed_build_log =
          std::to_string(trt_config.trt_detailed_build_log);
      auto trt_engine_cache_enable =
          std::to_string(trt_config.trt_engine_cache_enable);
      auto trt_timing_cache_enable =
          std::to_string(trt_config.trt_timing_cache_enable);
      auto trt_dump_subgraphs = std::to_string(trt_config.trt_dump_subgraphs);
      std::vector<TrtPairs> trt_options = {
          {"device_id", device_id.c_str()},
          {"trt_max_workspace_size", trt_max_workspace_size.c_str()},
          {"trt_max_partition_iterations",
           trt_max_partition_iterations.c_str()},
          {"trt_min_subgraph_size", trt_min_subgraph_size.c_str()},
          {"trt_fp16_enable", trt_fp16_enable.c_str()},
          {"trt_detailed_build_log", trt_detailed_build_log.c_str()},
          {"trt_engine_cache_enable", trt_engine_cache_enable.c_str()},
          {"trt_engine_cache_path", trt_config.trt_engine_cache_path.c_str()},
          {"trt_timing_cache_enable", trt_timing_cache_enable.c_str()},
          {"trt_timing_cache_path", trt_config.trt_timing_cache_path.c_str()},
          {"trt_dump_subgraphs", trt_dump_subgraphs.c_str()}};
      // ToDo : Trt configs
      // "trt_int8_enable"
      // "trt_int8_use_native_calibration_table"

      std::vector<const char *> option_keys, option_values;
      for (const TrtPairs &pair : trt_options) {
        option_keys.emplace_back(pair.op_keys);
        option_values.emplace_back(pair.op_values);
      }

      std::vector<std::string> available_providers =
          Ort::GetAvailableProviders();
      if (std::find(available_providers.begin(), available_providers.end(),
                    "TensorrtExecutionProvider") != available_providers.end()) {
        const auto &api = Ort::GetApi();

        OrtTensorRTProviderOptionsV2 *tensorrt_options = nullptr;
        OrtStatus *statusC =
            api.CreateTensorRTProviderOptions(&tensorrt_options);
        OrtStatus *statusU = api.UpdateTensorRTProviderOptions(
            tensorrt_options, option_keys.data(), option_values.data(),
            option_keys.size());
        sess_opts.AppendExecutionProvider_TensorRT_V2(*tensorrt_options);

        if (statusC) {
          OrtStatusFailure(statusC, os.str().c_str());
        }
        if (statusU) {
          OrtStatusFailure(statusU, os.str().c_str());
        }

        api.ReleaseTensorRTProviderOptions(tensorrt_options);
      }
      // break; is omitted here intentionally so that
      // if TRT not available, CUDA will be used
    }
    case Provider::kCUDA: {
      if (std::find(available_providers.begin(), available_providers.end(),
                    "CUDAExecutionProvider") != available_providers.end()) {
        int32_t device_id = 0;
        // Default OrtCudnnConvAlgoSearchExhaustive is extremely slow
        auto algo_search = OrtCudnnConvAlgoSearchHeuristic;
        if (provider_config != nullptr) {
          device_id = provider_config->device;
          algo_search = static_cast<OrtCudnnConvAlgoSearch>(
              provider_config->cuda_config.cudnn_conv_algo_search);
        }
#if ORT_API_VERSION >= 12
        // Remaining keys from the config file are forwarded verbatim to the
        // CUDA EP, e.g., gpu_mem_limit, arena_extend_strategy,
        // do_copy_in_default_stream. See
        // https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html
        // On the intentional TensorRT-to-CUDA fallthrough the config keys
        // are meant for TensorRT; forwarding them would make ORT reject
        // unknown options and lose the GPU fallback entirely.
        const std::unordered_map<std::string, std::string> kNoConfig;
        auto cuda_options = BuildCudaProviderOptions(
            p == Provider::kCUDA ? config : kNoConfig, device_id, algo_search);
        if (!GetCudaDeviceId(cuda_options, &device_id)) {
          SHERPA_ONNX_LOGE("Invalid CUDA device_id. CUDA provider is disabled");
          break;
        }
        if (!AppendCudaProviderV2(&sess_opts, cuda_options, os.str())) {
          break;
        }
#else
        OrtCUDAProviderOptions options;
        options.device_id = device_id;
        options.cudnn_conv_algo_search = algo_search;
        sess_opts.AppendExecutionProvider_CUDA(options);
#endif
        if (cuda_provider_info != nullptr) {
          *cuda_provider_info = {true, device_id};
        }
      } else {
        SHERPA_ONNX_LOGE(
            "Please compile with -DSHERPA_ONNX_ENABLE_GPU=ON. Available "
            "providers: %s. Fallback to cpu!",
            os.str().c_str());
      }
      break;
    }
    case Provider::kDirectML: {
#if defined(_WIN32) && SHERPA_ONNX_ENABLE_DIRECTML == 1
      sess_opts.DisableMemPattern();
      sess_opts.SetExecutionMode(ORT_SEQUENTIAL);
      int32_t device_id = 0;
      OrtStatus *status =
          OrtSessionOptionsAppendExecutionProvider_DML(sess_opts, device_id);
      if (status) {
        const auto &api = Ort::GetApi();
        const char *msg = api.GetErrorMessage(status);
        SHERPA_ONNX_LOGE("Failed to enable DirectML: %s. Fallback to cpu", msg);
        api.ReleaseStatus(status);
      }
#else
      SHERPA_ONNX_LOGE("DirectML is for Windows only. Fallback to cpu!");
#endif
      break;
    }
    case Provider::kCoreML: {
#if defined(__APPLE__) && (ORT_API_VERSION >= 15) && \
    !defined(SHERPA_ONNX_DISABLE_COREML)
      AppendCoreMLProvider(&sess_opts, BuildCoreMLProviderOptions(config),
                           os.str());
#else
      SHERPA_ONNX_LOGE(
          "CoreML is for Apple only since onnxruntime>=1.15. Fallback to cpu!");
#endif
      break;
    }
    case Provider::kNNAPI: {
#if defined(__ANDROID__) && defined(SHERPA_ONNX_HAS_NNAPI_FACTORY)
      const int32_t api_level = android_get_device_api_level();
      if (api_level < 27) {
        SHERPA_ONNX_LOGE(
            "Android NNAPI requires API level >= 27. Current API level %d. "
            "Fallback to cpu!",
            api_level);
        break;
      }

      if (std::find(available_providers.begin(), available_providers.end(),
                    "NnapiExecutionProvider") == available_providers.end()) {
        SHERPA_ONNX_LOGE(
            "NNAPI is not available. Available providers: %s. Fallback to "
            "cpu!",
            os.str().c_str());
        break;
      }

      SHERPA_ONNX_LOGE("Current API level %d ", api_level);

      // Please see
      // https://onnxruntime.ai/docs/execution-providers/NNAPI-ExecutionProvider.html#usage
      // to enable different flags
      // The flags come from the NNAPI_FLAG_* keys of the config file.
      uint32_t nnapi_flags = 0;
      if (!BuildNnapiFlags(config, &nnapi_flags)) {
        SHERPA_ONNX_LOGE("Invalid NNAPI options. Fallback to cpu!");
        break;
      }

      OrtStatus *status = OrtSessionOptionsAppendExecutionProvider_Nnapi(
          sess_opts, nnapi_flags);

      if (status) {
        const auto &api = Ort::GetApi();
        const char *msg = api.GetErrorMessage(status);
        SHERPA_ONNX_LOGE(
            "Failed to enable NNAPI: %s. Available providers: %s. Fallback to "
            "cpu",
            msg, os.str().c_str());
        api.ReleaseStatus(status);
      } else {
        SHERPA_ONNX_LOGE("Use nnapi");
      }
#elif defined(__ANDROID__)
      SHERPA_ONNX_LOGE(
          "This onnxruntime has no NNAPI support. Fallback to cpu!");
#else
      SHERPA_ONNX_LOGE("NNAPI is for Android only. Fallback to cpu");
#endif
      break;
    }
    case Provider::kSpacemiT: {
#if defined(SHERPA_ONNX_ENABLE_SPACEMIT)
      SHERPA_ONNX_LOGE("Use SpacemiT Execution Provider");
      // when using SpacemiT Execution Provider, set intra_op_num_threads and
      // inter_op_num_threads to 1 can improve performance.
      // all ops run on ep, no need to create multiple threads in onnxruntime.
      // ep will create SPACEMIT_EP_INTRA_THREAD_NUM threads as intra threads.
      std::unordered_map<std::string, std::string> provider_options(config);
      SHERPA_ONNX_LOGE("Set IntraOpNumThreads to 1");
      sess_opts.SetIntraOpNumThreads(1);
      SHERPA_ONNX_LOGE("Set InterOpNumThreads to 1");
      sess_opts.SetInterOpNumThreads(1);

      if (provider_options.find("SPACEMIT_EP_INTRA_THREAD_NUM") ==
          provider_options.end()) {
        SHERPA_ONNX_LOGE("Set SPACEMIT_EP_INTRA_THREAD_NUM to %d", num_threads);
        provider_options.emplace("SPACEMIT_EP_INTRA_THREAD_NUM",
                                 std::to_string(num_threads));
      }
      OrtStatus *sts =
          Ort::SessionOptionsSpaceMITEnvInit(sess_opts, provider_options);
      if (sts) {
        const auto &api = Ort::GetApi();
        const char *msg = api.GetErrorMessage(sts);
        SHERPA_ONNX_LOGE(
            "Failed to enable SpacemiT Execution Provider: %s. Fallback to cpu",
            msg);
        api.ReleaseStatus(sts);
      }
#else
      SHERPA_ONNX_LOGE(
          "SpacemiT Execution Provider is for SpacemiT AI-CPUs only. Fallback "
          "to cpu!");
#endif
      break;
    }
    case Provider::kOpenVINO: {
#if ORT_API_VERSION >= 17
      if (std::find(available_providers.begin(), available_providers.end(),
                    "OpenVINOExecutionProvider") == available_providers.end()) {
        SHERPA_ONNX_LOGE(
            "OpenVINOExecutionProvider is not available. Install an "
            "OpenVINO-enabled ONNX Runtime. Available providers: %s. "
            "Fallback to cpu!",
            os.str().c_str());
        break;
      }

      std::unordered_map<std::string, std::string> provider_options(config);
      provider_options.erase("DEBUG");
      if (provider_options.find("device_type") == provider_options.end()) {
        provider_options.emplace("device_type", "NPU");
      }

      std::vector<const char *> option_keys;
      std::vector<const char *> option_values;
      option_keys.reserve(provider_options.size());
      option_values.reserve(provider_options.size());
      for (const auto &kv : provider_options) {
        option_keys.push_back(kv.first.c_str());
        option_values.push_back(kv.second.c_str());
      }

      const auto &api = Ort::GetApi();
      OrtStatus *status = api.SessionOptionsAppendExecutionProvider_OpenVINO_V2(
          sess_opts, option_keys.data(), option_values.data(),
          option_keys.size());
      if (status) {
        const char *msg = api.GetErrorMessage(status);
        SHERPA_ONNX_LOGE(
            "Failed to enable OpenVINO Execution Provider: %s. Available "
            "providers: %s. Fallback to cpu",
            msg, os.str().c_str());
        api.ReleaseStatus(status);
      } else if (!has_graph_optimization_level) {
        // OpenVINO performs its own graph optimizations and recommends
        // receiving the original ONNX graph. Only disable ORT optimizations
        // after successfully enabling OpenVINO so that a CPU fallback keeps
        // its normal optimization level. Users can override this in the
        // config file.
        sess_opts.SetGraphOptimizationLevel(
            GraphOptimizationLevel::ORT_DISABLE_ALL);
      }
#else
      SHERPA_ONNX_LOGE(
          "OpenVINO requires ONNX Runtime 1.17 or newer. Current API version: "
          "%d. Fallback to cpu!",
          static_cast<int32_t>(ORT_API_VERSION));
#endif
      break;
    }
  }
  return sess_opts;
}

Ort::SessionOptions GetSessionOptions(const OnlineModelConfig &config) {
  return GetSessionOptionsImpl(config.num_threads,
                               config.provider_config.provider,
                               &config.provider_config);
}

Ort::SessionOptions GetSessionOptions(const OnlineModelConfig &config,
                                      const std::string &model_type) {
  /*
    Transducer models : Only encoder will run with tensorrt,
                        decoder and joiner will run with cuda
  */
  if (config.provider_config.provider == "trt" &&
      (model_type == "decoder" || model_type == "joiner")) {
    return GetSessionOptionsImpl(config.num_threads, "cuda",
                                 &config.provider_config);
  }

  // The transducer decoder and joiner are tiny, latency-sensitive graphs.
  // Keep them on CPU for OpenVINO: the encoder contains nearly all of the
  // compute and is the graph that benefits from NPU acceleration.
  std::string provider_name = config.provider_config.provider.substr(
      0, config.provider_config.provider.find(':'));
  if (ToLowerAscii(provider_name) == "openvino" &&
      (model_type == "decoder" || model_type == "joiner")) {
    return GetSessionOptionsImpl(config.num_threads, "cpu",
                                 &config.provider_config);
  }
  return GetSessionOptionsImpl(config.num_threads,
                               config.provider_config.provider,
                               &config.provider_config);
}

Ort::SessionOptions GetSessionOptions(const OfflineLMConfig &config) {
  return GetSessionOptionsImpl(config.lm_num_threads, config.lm_provider);
}

Ort::SessionOptions GetSessionOptions(const OnlineLMConfig &config) {
  return GetSessionOptionsImpl(config.lm_num_threads, config.lm_provider);
}

Ort::SessionOptions GetSessionOptions(int32_t num_threads,
                                      const std::string &provider_str) {
  return GetSessionOptionsImpl(num_threads, provider_str);
}

}  // namespace sherpa_onnx
