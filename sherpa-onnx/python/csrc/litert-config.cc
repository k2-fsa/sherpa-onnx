// sherpa-onnx/python/csrc/litert-config.cc
//
// Copyright (c)  2026  graehl
#include "sherpa-onnx/csrc/litert-config.h"

#include <string>

#include "sherpa-onnx/python/csrc/litert-config.h"

namespace sherpa_onnx {

void PybindLiteRtConfig(py::module *m) {
  using PyClass = LiteRtConfig;
  py::class_<PyClass>(*m, "LiteRtConfig")
      .def(py::init<>())
      .def(py::init([](const std::string &accelerator,
                       const std::string &dispatch_dir) {
             PyClass config;
             config.accelerator = accelerator;
             config.dispatch_dir = dispatch_dir;

             return config;
           }),
           py::arg("accelerator") = "cpu", py::arg("dispatch_dir") = "")
      .def_readwrite("accelerator", &PyClass::accelerator)
      .def_readwrite("dispatch_dir", &PyClass::dispatch_dir)
      .def("validate", &PyClass::Validate)
      .def("__str__", &PyClass::ToString);
}

}  // namespace sherpa_onnx
