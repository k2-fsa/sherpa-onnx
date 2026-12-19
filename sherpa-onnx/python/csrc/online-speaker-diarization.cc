// sherpa-onnx/python/csrc/online-speaker-diarization.cc

#include "sherpa-onnx/python/csrc/online-speaker-diarization.h"

#include <stdexcept>
#include <string>
#include <vector>

#include "sherpa-onnx/csrc/online-speaker-diarization.h"

namespace sherpa_onnx {

void PybindOnlineSpeakerDiarization(py::module *m) {
  using Config = OnlineSpeakerDiarizationConfig;
  py::class_<Config>(*m, "OnlineSpeakerDiarizationConfig")
      .def(py::init<std::string, int32_t, int32_t, bool, std::string>(),
           py::arg("model") = "", py::arg("latency_ms") = 1040,
           py::arg("num_threads") = 1, py::arg("debug") = false,
           py::arg("provider") = "cpu")
      .def_readwrite("model", &Config::model)
      .def_readwrite("latency_ms", &Config::latency_ms)
      .def_readwrite("num_threads", &Config::num_threads)
      .def_readwrite("debug", &Config::debug)
      .def_readwrite("provider", &Config::provider)
      .def("validate", &Config::Validate)
      .def("__str__", &Config::ToString);

  using Result = OnlineSpeakerDiarizationResult;
  py::class_<Result>(*m, "OnlineSpeakerDiarizationResult")
      .def_readonly("start_frame", &Result::start_frame)
      .def_readonly("frame_shift", &Result::frame_shift)
      .def_readonly("speaker_activity", &Result::speaker_activity,
                    "One mask per frame. Bit i indicates speaker i is active.");

  using Stream = OnlineSpeakerDiarizationStream;
  py::class_<Stream>(*m, "OnlineSpeakerDiarizationStream")
      .def(
          "accept_waveform",
          [](Stream &stream, int32_t sample_rate,
             const std::vector<float> &samples) {
            if (samples.size() > INT32_MAX) {
              throw std::length_error("Audio packet too large");
            }
            stream.AcceptWaveform(sample_rate, samples.data(), samples.size());
          },
          py::arg("sample_rate"), py::arg("samples"))
      .def("input_finished", &Stream::InputFinished);

  using PyClass = OnlineSpeakerDiarization;
  py::class_<PyClass>(*m, "OnlineSpeakerDiarization")
      .def(py::init<const Config &>(), py::arg("config"))
      .def_property_readonly("sample_rate", &PyClass::SampleRate)
      .def("create_stream", &PyClass::CreateStream)
      .def("is_ready", &PyClass::IsReady, py::arg("stream"))
      .def("decode_stream", &PyClass::DecodeStream, py::arg("stream"),
           py::call_guard<py::gil_scoped_release>())
      .def("get_result", &PyClass::GetResult, py::arg("stream"),
           py::return_value_policy::copy)
      .def("reset", &PyClass::Reset, py::arg("stream"));
}

}  // namespace sherpa_onnx
