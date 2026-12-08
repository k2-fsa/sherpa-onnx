// sherpa-onnx/python/csrc/kaldi-model-config.cc
//
// Copyright (c)  2026  Xiaomi Corporation
#include "sherpa-onnx/csrc/kaldi-model-config.h"

#include <string>

#include "sherpa-onnx/python/csrc/kaldi-model-config.h"

namespace sherpa_onnx {

void PybindKaldiModelConfig(py::module *m) {
  using PyClass = KaldiModelConfig;
  py::class_<PyClass>(*m, "KaldiModelConfig")
      .def(py::init<>())
      .def(py::init<const std::string &>(), py::arg("model_dir"))
      .def_readwrite("model_dir", &PyClass::model_dir)
      .def("__str__", &PyClass::ToString);
}

}  // namespace sherpa_onnx
