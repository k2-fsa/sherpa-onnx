// sherpa-onnx/python/csrc/online-stream.cc
//
// Copyright (c)  2023  Xiaomi Corporation

#include "sherpa-onnx/python/csrc/online-stream.h"

#include <stdexcept>
#include <vector>

#include "sherpa-onnx/csrc/online-stream.h"

namespace sherpa_onnx {

static constexpr const char *kOnlineStreamClassDoc = R"doc(
Represents one online audio stream.

An ``OnlineStream`` manages the input audio features for a single decoding
session. Use ``accept_waveform`` to feed audio and ``input_finished`` to
signal the end of input.
)doc";

constexpr const char *kAcceptWaveformUsage = R"(
Process audio samples.

Args:
  sample_rate:
    Sample rate of the input samples. Diarization requires the model sample
    rate. ASR and VAD resample the input when needed.
  waveform:
    A 1-D float32 tensor containing audio samples. It must be normalized
    to the range [-1, 1].
)";

static constexpr const char *kInputFinishedDoc = R"doc(
Signal that no more audio will be fed into the stream. After calling this,
the stream will flush any remaining buffered audio and mark input as
complete.
)doc";

constexpr const char *kGetFramesUsage = R"(
Get n frames starting from the given frame index.
(hint: intended for debugging, for comparing FBANK features across pipelines)

Args:
  frame_index:
    The starting frame index
  n:
    Number of frames to get.
Return:
  Return a 2-D tensor of shape (n, feature_dim).
  which is flattened into a 1-D vector (flattened in row major).
  Unflatten in python with:
    `features = np.reshape(arr, (n, feature_dim))`
)";

void PybindOnlineStream(py::module *m) {
  using PyClass = OnlineStream;
  py::class_<PyClass>(*m, "OnlineStream", kOnlineStreamClassDoc)
      .def(
          "accept_waveform",
          [](PyClass &self, float sample_rate,
             const std::vector<float> &waveform) {
            if (waveform.size() > INT32_MAX) {
              throw std::length_error("Audio packet too large");
            }
            self.AcceptWaveform(sample_rate, waveform.data(), waveform.size());
          },
          py::arg("sample_rate"), py::arg("waveform"), kAcceptWaveformUsage,
          py::call_guard<py::gil_scoped_release>())
      .def("input_finished", &PyClass::InputFinished, kInputFinishedDoc,
           py::call_guard<py::gil_scoped_release>())
      .def("set_option", &PyClass::SetOption, py::arg("key"), py::arg("value"),
           py::call_guard<py::gil_scoped_release>())
      .def("has_option", &PyClass::HasOption, py::arg("key"),
           py::call_guard<py::gil_scoped_release>())
      .def("get_option", &PyClass::GetOption, py::arg("key"),
           py::call_guard<py::gil_scoped_release>())
      .def("get_frames", &PyClass::GetFrames, py::arg("frame_index"),
           py::arg("n"), kGetFramesUsage,
           py::call_guard<py::gil_scoped_release>());
}

}  // namespace sherpa_onnx
