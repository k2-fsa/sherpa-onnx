// sherpa-onnx/python/csrc/offline-machine-translation-model-config.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/python/csrc/offline-machine-translation-model-config.h"

#include <cstdint>
#include <string>

#include "sherpa-onnx/csrc/offline-machine-translation-model-config.h"
#include "sherpa-onnx/csrc/offline-machine-translation.h"
#include "sherpa-onnx/python/csrc/offline-machine-translation-voxnexus-model-config.h"

namespace sherpa_onnx {
namespace {

static constexpr const char *kRuntimeConfigDoc = R"doc(
ONNX Runtime settings for machine translation.

``num_threads`` defaults to 1. ``provider`` is usually ``"cpu"`` and depends
on the ONNX Runtime build.
)doc";

static constexpr const char *kConfigDoc = R"doc(
Default settings for an OfflineMachineTranslation instance.

Set ``model_config`` and the source and target language identifiers. Long text
is split into bounded chunks by default.
)doc";

}  // namespace

void PybindOfflineMachineTranslationModelConfig(py::module *m) {
  PybindOfflineMachineTranslationVoxNexusModelConfig(m);

  using PyClass = OfflineMachineTranslationModelConfig;
  py::class_<PyClass>(*m, "OfflineMachineTranslationModelConfig",
                      kRuntimeConfigDoc)
      .def(py::init<>())
      .def(
          py::init([](const OfflineMachineTranslationVoxNexusModelConfig &model,
                      int32_t num_threads, const std::string &provider,
                      bool debug) {
            PyClass config;
            config.voxnexus = model;
            config.num_threads = num_threads;
            config.provider = provider;
            config.debug = debug;
            return config;
          }),
          py::arg("voxnexus") = OfflineMachineTranslationVoxNexusModelConfig{},
          py::arg("num_threads") = 1, py::arg("provider") = "cpu",
          py::arg("debug") = false)
      .def_readwrite("voxnexus", &PyClass::voxnexus)
      .def_readwrite("num_threads", &PyClass::num_threads)
      .def_readwrite("provider", &PyClass::provider)
      .def_readwrite("debug", &PyClass::debug)
      .def("validate",
           static_cast<bool (PyClass::*)() const>(&PyClass::Validate))
      .def("__str__", &PyClass::ToString);
}

void PybindOfflineMachineTranslationConfig(py::module *m) {
  using PyClass = OfflineMachineTranslationConfig;
  py::class_<PyClass>(*m, "OfflineMachineTranslationConfig", kConfigDoc)
      .def(py::init<>())
      .def(py::init([](const OfflineMachineTranslationModelConfig &model,
                       const std::string &source_language,
                       const std::string &target_language,
                       int32_t max_source_tokens, int32_t max_new_tokens,
                       bool split_text) {
             PyClass config;
             config.model_config = model;
             config.source_language = source_language;
             config.target_language = target_language;
             config.max_source_tokens = max_source_tokens;
             config.max_new_tokens = max_new_tokens;
             config.split_text = split_text;
             return config;
           }),
           py::arg("model") = OfflineMachineTranslationModelConfig{},
           py::arg("source_language") = "", py::arg("target_language") = "",
           py::arg("max_source_tokens") = 64, py::arg("max_new_tokens") = 128,
           py::arg("split_text") = true)
      .def_readwrite("model_config", &PyClass::model_config)
      .def_readwrite("source_language", &PyClass::source_language)
      .def_readwrite("target_language", &PyClass::target_language)
      .def_readwrite("max_source_tokens", &PyClass::max_source_tokens)
      .def_readwrite("max_new_tokens", &PyClass::max_new_tokens)
      .def_readwrite("split_text", &PyClass::split_text)
      .def("validate",
           static_cast<bool (PyClass::*)() const>(&PyClass::Validate))
      .def("__str__", &PyClass::ToString);
}

}  // namespace sherpa_onnx
