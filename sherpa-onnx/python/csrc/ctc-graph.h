// sherpa-onnx/python/csrc/ctc-graph.h
//
// Copyright (c)  2026  Xiaomi Corporation

#ifndef SHERPA_ONNX_PYTHON_CSRC_CTC_GRAPH_H_
#define SHERPA_ONNX_PYTHON_CSRC_CTC_GRAPH_H_

#include <memory>

#include "fst/fst.h"
#include "sherpa-onnx/python/csrc/sherpa-onnx.h"

namespace sherpa_onnx {

// We wrap the graph instead of binding fst::Fst<fst::StdArc> itself, since
// another module, e.g., kaldifst, may register that type with pybind11.
struct CtcGraph {
  // Shared with each stream created with the graph. It is never empty.
  std::shared_ptr<const fst::Fst<fst::StdArc>> impl;
};

void PybindCtcGraph(py::module *m);

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_PYTHON_CSRC_CTC_GRAPH_H_
