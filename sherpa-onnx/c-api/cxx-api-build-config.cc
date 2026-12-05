// sherpa-onnx/c-api/cxx-api-build-config.cc
//
// Copyright (c) 2026 sherpa-onnx contributors

#include <string>

#if defined(__GLIBCXX__) && defined(_GLIBCXX_USE_CXX11_ABI) && \
    _GLIBCXX_USE_CXX11_ABI == 1
#define SHERPA_ONNX_CXX11_ABI_MARKER "1"
#elif defined(__GLIBCXX__) && defined(_GLIBCXX_USE_CXX11_ABI) && \
    _GLIBCXX_USE_CXX11_ABI == 0
#define SHERPA_ONNX_CXX11_ABI_MARKER "0"
#else
#define SHERPA_ONNX_CXX11_ABI_MARKER "unknown"
#endif

extern "C" {
extern const char sherpa_onnx_cxx_api_libstdcxx_abi[]
    __attribute__((visibility("hidden"))) =
        "sherpa-onnx-cxx-api-libstdcxx-abi=" SHERPA_ONNX_CXX11_ABI_MARKER;
}
