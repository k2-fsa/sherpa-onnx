// sherpa-onnx/csrc/lite_rt/macros.h
//
// Copyright (c)  2026  graehl

#ifndef SHERPA_ONNX_CSRC_LITE_RT_MACROS_H_
#define SHERPA_ONNX_CSRC_LITE_RT_MACROS_H_

#include "litert/c/litert_common.h"
#include "sherpa-onnx/csrc/macros.h"

// LiteRT's C API reports failure by status; none of these calls can be
// recovered from, so each failure names its call and ends the program.
#define SHERPA_ONNX_LITERT_CHECK(call)                              \
  do {                                                              \
    LiteRtStatus litert_status = (call);                            \
    if (litert_status != kLiteRtStatusOk) {                         \
      SHERPA_ONNX_LOGE("LiteRT call failed with status %d: %s",     \
                       static_cast<int32_t>(litert_status), #call); \
      SHERPA_ONNX_EXIT(-1);                                         \
    }                                                               \
  } while (0)

#endif  // SHERPA_ONNX_CSRC_LITE_RT_MACROS_H_
