// sherpa-onnx/jni/ctc-graph.h
//
// Copyright (c)  2026  Xiaomi Corporation

#ifndef SHERPA_ONNX_JNI_CTC_GRAPH_H_
#define SHERPA_ONNX_JNI_CTC_GRAPH_H_

#include <memory>

#include "fst/fst.h"

namespace sherpa_onnx {

// The native object behind the Java and Kotlin class CtcGraph
struct CtcGraph {
  // Shared with each stream created with the graph. It is never empty.
  std::shared_ptr<const fst::Fst<fst::StdArc>> impl;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_JNI_CTC_GRAPH_H_
