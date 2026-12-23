// sherpa-onnx/python/csrc/ctc-graph.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/python/csrc/ctc-graph.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "sherpa-onnx/csrc/fst-utils.h"

namespace sherpa_onnx {

static constexpr const char *kCtcGraphDoc = R"doc(
Decoding graph for CTC models.

It is read-only, so many streams can share it. Each stream created with it keeps
it alive. See ``OnlineRecognizer.create_stream()``.
)doc";

static constexpr const char *kCtcGraphInitDoc = R"doc(
Load a decoding graph.

Args:
  filename:
    Path to an ``H.fst``, ``HL.fst``, or ``HLG.fst``. A ``ValueError`` is raised
    if it cannot be read.
)doc";

void PybindCtcGraph(py::module *m) {
  using PyClass = CtcGraph;
  py::class_<PyClass>(*m, "CtcGraph", kCtcGraphDoc)
      .def(py::init([](const std::string &filename) {
             std::shared_ptr<const fst::Fst<fst::StdArc>> graph;
             {
               // pybind11 needs the GIL to register the returned object, so
               // release it only while reading
               py::gil_scoped_release release;
               graph = ReadCtcGraph(filename);
             }

             if (!graph) {
               throw std::invalid_argument(
                   "Failed to read the decoding graph '" + filename + "'");
             }

             return std::make_unique<CtcGraph>(CtcGraph{std::move(graph)});
           }),
           py::arg("filename"), kCtcGraphInitDoc);
}

}  // namespace sherpa_onnx
