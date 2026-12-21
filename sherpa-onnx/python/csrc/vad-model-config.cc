// sherpa-onnx/python/csrc/vad-model-config.h
//
// Copyright (c)  2023  Xiaomi Corporation

#include "sherpa-onnx/python/csrc/vad-model-config.h"

#include <memory>
#include <string>

#include "sherpa-onnx/csrc/vad-model-config.h"
#include "sherpa-onnx/csrc/fire-red-vad-model-config.h"
#include "sherpa-onnx/python/csrc/nomo-pvad-model-config.h"
#include "sherpa-onnx/python/csrc/silero-vad-model-config.h"
#include "sherpa-onnx/python/csrc/ten-vad-model-config.h"

namespace sherpa_onnx {

void PybindVadModelConfig(py::module *m) {
  PybindSileroVadModelConfig(m);
  PybindTenVadModelConfig(m);
  PybindNomoPvadModelConfig(m);

  using FireRedConfig = FireRedVadModelConfig;
  py::class_<FireRedConfig>(*m, "FireRedVadModelConfig")
      .def(py::init<>())
      .def(py::init([](const std::string &model, float threshold,
                       float min_silence_duration, float min_speech_duration,
                       float max_speech_duration)
                        -> std::unique_ptr<FireRedConfig> {
             auto ans = std::make_unique<FireRedConfig>();

             ans->model = model;
             ans->threshold = threshold;
             ans->min_silence_duration = min_silence_duration;
             ans->min_speech_duration = min_speech_duration;
             ans->max_speech_duration = max_speech_duration;

             return ans;
           }),
           py::arg("model"), py::arg("threshold") = 0.5,
           py::arg("min_silence_duration") = 0.25,
           py::arg("min_speech_duration") = 0.25,
           py::arg("max_speech_duration") = 20)
      .def_readwrite("model", &FireRedConfig::model)
      .def_readwrite("threshold", &FireRedConfig::threshold)
      .def_readwrite("min_silence_duration",
                     &FireRedConfig::min_silence_duration)
      .def_readwrite("min_speech_duration",
                     &FireRedConfig::min_speech_duration)
      .def_readwrite("max_speech_duration",
                     &FireRedConfig::max_speech_duration)
      .def("validate",
           static_cast<bool (FireRedConfig::*)() const>(
               &FireRedConfig::Validate))
      .def("__str__", &FireRedConfig::ToString);

  using PyClass = VadModelConfig;
  py::class_<PyClass>(*m, "VadModelConfig")
      .def(py::init<>())
      // The 6-argument constructor is registered first so that existing
      // positional calls such as VadModelConfig(silero, ten, 16000, 1,
      // "cpu", False) keep working.
      .def(py::init<const SileroVadModelConfig &, const TenVadModelConfig &,
                    int32_t, int32_t, const std::string &, bool>(),
           py::arg("silero_vad") = SileroVadModelConfig{},
           py::arg("ten_vad") = TenVadModelConfig{},
           py::arg("sample_rate") = 16000, py::arg("num_threads") = 1,
           py::arg("provider") = "cpu", py::arg("debug") = false)
      .def(py::init<const SileroVadModelConfig &, const TenVadModelConfig &,
                    const FireRedVadModelConfig &, int32_t, int32_t,
                    const std::string &, bool>(),
           py::arg("silero_vad") = SileroVadModelConfig{},
           py::arg("ten_vad") = TenVadModelConfig{},
           py::arg("fire_red_vad") = FireRedVadModelConfig{},
           py::arg("sample_rate") = 16000, py::arg("num_threads") = 1,
           py::arg("provider") = "cpu", py::arg("debug") = false)
      .def(py::init<const SileroVadModelConfig &, const TenVadModelConfig &,
                    const NomoPvadModelConfig &, int32_t, int32_t,
                    const std::string &, bool>(),
           py::arg("silero_vad") = SileroVadModelConfig{},
           py::arg("ten_vad") = TenVadModelConfig{},
           py::arg("nomo_pvad") = NomoPvadModelConfig{},
           py::arg("sample_rate") = 16000, py::arg("num_threads") = 1,
           py::arg("provider") = "cpu", py::arg("debug") = false)
      .def_readwrite("silero_vad", &PyClass::silero_vad)
      .def_readwrite("ten_vad", &PyClass::ten_vad)
      .def_readwrite("fire_red_vad", &PyClass::fire_red_vad)
      .def_readwrite("nomo_pvad", &PyClass::nomo_pvad)
      .def_readwrite("sample_rate", &PyClass::sample_rate,
                     "Deprecated and ignored; use vad.sample_rate instead.")
      .def_readwrite("num_threads", &PyClass::num_threads)
      .def_readwrite("provider", &PyClass::provider)
      .def_readwrite("debug", &PyClass::debug)
      .def("__str__", &PyClass::ToString)
      .def("validate",
           static_cast<bool (VadModelConfig::*)() const>(&PyClass::Validate));
}

}  // namespace sherpa_onnx
