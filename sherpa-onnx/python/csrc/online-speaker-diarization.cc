// sherpa-onnx/python/csrc/online-speaker-diarization.cc

#include "sherpa-onnx/python/csrc/online-speaker-diarization.h"

#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "sherpa-onnx/csrc/online-speaker-diarization.h"

namespace sherpa_onnx {
namespace {

struct PyDiarizationStream {
  explicit PyDiarizationStream(const OnlineSpeakerDiarization &diarizer)
      : stream(diarizer.CreateStream()) {}

  std::unique_ptr<OnlineSpeakerDiarizationStream> stream;
  std::mutex mutex;
};

}  // namespace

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

  using Stream = PyDiarizationStream;
  py::class_<Stream>(*m, "OnlineSpeakerDiarizationStream",
                     "Use one stream per recording. Order calls per stream.")
      .def(
          "accept_waveform",
          [](Stream &stream, int32_t sample_rate,
             const std::vector<float> &samples) {
            if (samples.size() > INT32_MAX) {
              throw std::length_error("Audio packet too large");
            }
            py::gil_scoped_release release;
            std::scoped_lock lock(stream.mutex);
            stream.stream->AcceptWaveform(sample_rate, samples.data(),
                                          samples.size());
          },
          py::arg("sample_rate"), py::arg("samples"))
      .def("input_finished", [](Stream &stream) {
        py::gil_scoped_release release;
        std::scoped_lock lock(stream.mutex);
        stream.stream->InputFinished();
      });

  using PyClass = OnlineSpeakerDiarization;
  py::class_<PyClass>(*m, "OnlineSpeakerDiarization")
      .def(py::init<const Config &>(), py::arg("config"))
      .def_property_readonly("sample_rate", &PyClass::SampleRate)
      .def("create_stream",
           [](const PyClass &sd) { return std::make_unique<Stream>(sd); })
      .def(
          "is_ready",
          [](const PyClass &sd, Stream &stream) {
            py::gil_scoped_release release;
            std::scoped_lock lock(stream.mutex);
            return sd.IsReady(stream.stream.get());
          },
          py::arg("stream"))
      .def(
          "decode_stream",
          [](const PyClass &sd, Stream &stream) {
            py::gil_scoped_release release;
            std::scoped_lock lock(stream.mutex);
            sd.DecodeStream(stream.stream.get());
          },
          py::arg("stream"))
      .def(
          "get_result",
          [](const PyClass &sd, Stream &stream) {
            py::gil_scoped_release release;
            std::scoped_lock lock(stream.mutex);
            return sd.GetResult(stream.stream.get());
          },
          py::arg("stream"))
      .def(
          "reset",
          [](const PyClass &sd, Stream &stream) {
            py::gil_scoped_release release;
            std::scoped_lock lock(stream.mutex);
            sd.Reset(stream.stream.get());
          },
          py::arg("stream"));
}

}  // namespace sherpa_onnx
