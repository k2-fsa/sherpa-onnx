// sherpa-onnx/python/csrc/online-speaker-diarization.cc
//
// Copyright (c)  2026  Xiaomi Corporation
// Copyright (c)  2026  Pingfeng Luo

#include "sherpa-onnx/python/csrc/online-speaker-diarization.h"

#include <string>

#include "sherpa-onnx/csrc/online-speaker-diarization.h"

namespace sherpa_onnx {

void PybindOnlineSpeakerDiarization(py::module *m) {
  using Config = OnlineSpeakerDiarizationConfig;
  py::class_<Config>(*m, "OnlineSpeakerDiarizationConfig")
      .def(py::init<std::string, int32_t, int32_t, bool, std::string>(),
           py::arg("model") = "", py::arg("chunk_size_ms") = 0,
           py::arg("num_threads") = 1, py::arg("debug") = false,
           py::arg("provider") = "cpu")
      .def_readwrite("model", &Config::model)
      .def_readwrite("chunk_size_ms", &Config::chunk_size_ms,
                     "Step excluding lookahead (0: model default). Nemotron 3: "
                     "latency_ms = chunk_size_ms + 80 * right_context_frames.")
      .def_readwrite("num_threads", &Config::num_threads)
      .def_readwrite("debug", &Config::debug)
      .def_readwrite("provider", &Config::provider)
      .def("validate", &Config::Validate)
      .def("__str__", &Config::ToString);

  using Result = OnlineSpeakerDiarizationResult;
  py::class_<Result>(*m, "OnlineSpeakerDiarizationResult")
      .def_readonly("start_frame", &Result::start_frame)
      .def_readonly("frame_shift", &Result::frame_shift)
      .def_readonly("num_speaker_slots", &Result::num_speaker_slots)
      .def_property_readonly("num_frames", &Result::NumFrames)
      .def_readonly("speaker_activity", &Result::speaker_activity,
                    "Byte-aligned frame masks, low bit first.");

  using PyClass = OnlineSpeakerDiarization;
  py::class_<PyClass>(*m, "OnlineSpeakerDiarization")
      .def(py::init<const Config &>(), py::arg("config"))
      .def_property_readonly("sample_rate", &PyClass::SampleRate)
      .def("create_stream", &PyClass::CreateStream,
           py::call_guard<py::gil_scoped_release>())
      .def("is_ready", &PyClass::IsReady, py::arg("stream"),
           py::call_guard<py::gil_scoped_release>())
      .def("decode_stream", &PyClass::DecodeStream, py::arg("stream"),
           py::call_guard<py::gil_scoped_release>())
      .def("get_result", &PyClass::GetResult, py::arg("stream"),
           py::call_guard<py::gil_scoped_release>())
      .def("reset", &PyClass::Reset, py::arg("stream"),
           py::call_guard<py::gil_scoped_release>());
}

}  // namespace sherpa_onnx
