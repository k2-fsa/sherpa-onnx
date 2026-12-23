// sherpa-onnx/python/csrc/offline-machine-translation-voxnexus-model-config.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/python/csrc/offline-machine-translation-voxnexus-model-config.h"

#include <string>

#include "sherpa-onnx/csrc/offline-machine-translation-voxnexus-model-config.h"

namespace sherpa_onnx {

static constexpr const char *kVoxNexusModelConfigDoc = R"doc(
Paths to the VoxNexus-MT ONNX encoder, decoder, and tokenizer files.

Keep any external weight data file beside the ONNX graphs, as in the released
model package.
)doc";

void PybindOfflineMachineTranslationVoxNexusModelConfig(py::module *m) {
  using PyClass = OfflineMachineTranslationVoxNexusModelConfig;
  py::class_<PyClass>(*m, "OfflineMachineTranslationVoxNexusModelConfig",
                      kVoxNexusModelConfigDoc)
      .def(py::init<>())
      .def(py::init([](const std::string &encoder, const std::string &decoder,
                       const std::string &tokenizer) {
             PyClass config;
             config.encoder = encoder;
             config.decoder = decoder;
             config.tokenizer = tokenizer;
             return config;
           }),
           py::arg("encoder") = "", py::arg("decoder") = "",
           py::arg("tokenizer") = "")
      .def_readwrite("encoder", &PyClass::encoder)
      .def_readwrite("decoder", &PyClass::decoder)
      .def_readwrite("tokenizer", &PyClass::tokenizer)
      .def("validate",
           static_cast<bool (PyClass::*)() const>(&PyClass::Validate))
      .def("__str__", &PyClass::ToString);
}

}  // namespace sherpa_onnx
