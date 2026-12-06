// sherpa-onnx/python/csrc/voice-activity-detector.cc
//
// Copyright (c)  2023  Xiaomi Corporation

#include "sherpa-onnx/python/csrc/voice-activity-detector.h"

#include <vector>

#include "sherpa-onnx/csrc/online-stream.h"
#include "sherpa-onnx/csrc/voice-activity-detector.h"

namespace sherpa_onnx {

void PybindSpeechSegment(py::module *m) {
  using PyClass = SpeechSegment;
  py::class_<PyClass>(*m, "SpeechSegment")
      .def_property_readonly("start",
                             [](const PyClass &self) { return self.start; })
      .def_property_readonly("samples",
                             [](const PyClass &self) { return self.samples; });
}

static constexpr const char *kAcceptWaveformDoc = R"doc(
Feed audio samples to the VAD.

Args:
  samples:
    A 1-D float32 array of audio samples. The sample rate must match
    the one configured in ``VadModelConfig``.
)doc";

static constexpr const char *kIsSpeechDetectedDoc = R"doc(
Return True if speech is currently being detected.
)doc";

static constexpr const char *kEmptyDoc = R"doc(
Return True if there are no queued speech segments.
)doc";

static constexpr const char *kFrontDoc = R"doc(
Return the first queued speech segment.

It is an error to access this property when ``empty()`` returns True.
)doc";

static constexpr const char *kPopDoc = R"doc(
Remove the first queued speech segment.

It is an error to call this when ``empty()`` returns True.
)doc";

static constexpr const char *kClearDoc = R"doc(
Remove all queued speech segments.
)doc";

static constexpr const char *kFlushDoc = R"doc(
Flush the buffered tail samples so that the last segment is finalized.
)doc";

static constexpr const char *kResetDoc = R"doc(
Reset the VAD internal state. Call this before processing a new audio stream.
)doc";

static constexpr const char *kCreateStreamDoc = R"doc(
Create a new VAD stream sharing this detector's model.

Each stream keeps its own VAD state. Feed it with
``stream.accept_waveform(sample_rate, samples)``, drive it with
``is_ready(stream)`` and ``process(stream)``, and read its segments with
``empty(stream)``, ``front_of(stream)`` and ``pop(stream)``.

Note:
  A detector processes either the samples of its own
  ``accept_waveform()`` or the streams it has created; do not mix the
  two for one detector.
)doc";

static constexpr const char *kIsReadyDoc = R"doc(
Return True if the stream holds at least one window of samples.

Args:
  stream:
    A stream returned by ``create_stream()``.
)doc";

static constexpr const char *kProcessDoc = R"doc(
Process one window of the stream. Do nothing if ``is_ready(stream)``
returns False.

Args:
  stream:
    A stream returned by ``create_stream()``.
)doc";

static constexpr const char *kEmptyStreamDoc = R"doc(
Return True if the stream has no queued speech segments.

Args:
  stream:
    A stream returned by ``create_stream()``.
)doc";

static constexpr const char *kPopStreamDoc = R"doc(
Remove the first queued speech segment of the stream.

It is an error to call this when ``empty(stream)`` returns True.

Args:
  stream:
    A stream returned by ``create_stream()``.
)doc";

static constexpr const char *kClearStreamDoc = R"doc(
Remove all queued speech segments of the stream.

Args:
  stream:
    A stream returned by ``create_stream()``.
)doc";

static constexpr const char *kIsSpeechDetectedStreamDoc = R"doc(
Return True if speech is currently being detected in the stream.

Args:
  stream:
    A stream returned by ``create_stream()``.
)doc";

static constexpr const char *kFrontOfDoc = R"doc(
Return the first queued speech segment of the stream.

It is an error to call this when ``empty(stream)`` returns True. The
returned reference is valid until the next call of any methods of this
class.

Args:
  stream:
    A stream returned by ``create_stream()``.
)doc";

static constexpr const char *kCurrentSegmentOfDoc = R"doc(
Return the current speech segment of the stream.

It is empty if ``is_speech_detected(stream)`` returns False.

Args:
  stream:
    A stream returned by ``create_stream()``.
)doc";

static constexpr const char *kResetStreamDoc = R"doc(
Reset the stream so that it can be used as a fresh one.

Args:
  stream:
    A stream returned by ``create_stream()``.
)doc";

static constexpr const char *kFlushStreamDoc = R"doc(
Flush the stream so that the last speech segment is finalized.

Args:
  stream:
    A stream returned by ``create_stream()``.
)doc";

void PybindVoiceActivityDetector(py::module *m) {
  PybindSpeechSegment(m);
  using PyClass = VoiceActivityDetector;
  py::class_<PyClass>(*m, "VoiceActivityDetector",
                      R"(
1. It is an error to call the front property when the method empty() returns True
2. The property front returns a reference, which is valid until the next call of any
   methods of this class
3. When speech is detected, the method is_speech_detected() return True, you can
   use the property current_segment to get the speech samples since
   is_speech_detected() returns true
4. When is_speech_detected() is changed from True to False, the method
   empty() returns False.
5. create_stream() serves several audio inputs with one model: each stream keeps
   its own state. Feed a stream with stream.accept_waveform(sample_rate, samples),
   drive it with is_ready(stream)/process(stream), and read its segments with
   empty(stream)/front_of(stream)/pop(stream). Streams of one detector can be
   processed from different threads. A detector processes either the samples of
   its own accept_waveform() or the streams it created; do not mix the two.
      )")
      .def(py::init<const VadModelConfig &, float>(), py::arg("config"),
           py::arg("buffer_size_in_seconds") = 60,
           py::call_guard<py::gil_scoped_release>())
      .def(
          "accept_waveform",
          [](PyClass &self, const std::vector<float> &samples) {
            self.AcceptWaveform(samples.data(), samples.size());
          },
          py::arg("samples"), kAcceptWaveformDoc,
          py::call_guard<py::gil_scoped_release>())
      .def_property_readonly("config", &PyClass::GetConfig)
      .def("create_stream", &PyClass::CreateStream, kCreateStreamDoc,
           py::call_guard<py::gil_scoped_release>())
      .def("is_ready", &PyClass::IsReady, py::arg("stream"), kIsReadyDoc,
           py::call_guard<py::gil_scoped_release>())
      .def("process", &PyClass::Process, py::arg("stream"), kProcessDoc,
           py::call_guard<py::gil_scoped_release>())
      .def("empty",
           static_cast<bool (PyClass::*)() const>(&PyClass::Empty), kEmptyDoc,
           py::call_guard<py::gil_scoped_release>())
      .def(
          "empty",
          static_cast<bool (PyClass::*)(const OnlineStream *) const>(
              &PyClass::Empty),
          py::arg("stream"), kEmptyStreamDoc,
          py::call_guard<py::gil_scoped_release>())
      .def("pop", static_cast<void (PyClass::*)()>(&PyClass::Pop), kPopDoc,
           py::call_guard<py::gil_scoped_release>())
      .def(
          "pop",
          static_cast<void (PyClass::*)(const OnlineStream *)>(&PyClass::Pop),
          py::arg("stream"), kPopStreamDoc,
          py::call_guard<py::gil_scoped_release>())
      .def("clear", static_cast<void (PyClass::*)()>(&PyClass::Clear),
           kClearDoc, py::call_guard<py::gil_scoped_release>())
      .def(
          "clear",
          static_cast<void (PyClass::*)(const OnlineStream *) const>(
              &PyClass::Clear),
          py::arg("stream"), kClearStreamDoc,
          py::call_guard<py::gil_scoped_release>())
      .def("is_speech_detected",
           static_cast<bool (PyClass::*)() const>(&PyClass::IsSpeechDetected),
           kIsSpeechDetectedDoc, py::call_guard<py::gil_scoped_release>())
      .def(
          "is_speech_detected",
          static_cast<bool (PyClass::*)(const OnlineStream *) const>(
              &PyClass::IsSpeechDetected),
          py::arg("stream"), kIsSpeechDetectedStreamDoc,
          py::call_guard<py::gil_scoped_release>())
      .def("reset",
           static_cast<void (PyClass::*)() const>(&PyClass::Reset), kResetDoc,
           py::call_guard<py::gil_scoped_release>())
      .def(
          "reset",
          static_cast<void (PyClass::*)(const OnlineStream *) const>(
              &PyClass::Reset),
          py::arg("stream"), kResetStreamDoc,
          py::call_guard<py::gil_scoped_release>())
      .def("flush",
           static_cast<void (PyClass::*)() const>(&PyClass::Flush), kFlushDoc,
           py::call_guard<py::gil_scoped_release>())
      .def(
          "flush",
          static_cast<void (PyClass::*)(const OnlineStream *) const>(
              &PyClass::Flush),
          py::arg("stream"), kFlushStreamDoc,
          py::call_guard<py::gil_scoped_release>())
      .def_property_readonly(
          "front",
          static_cast<const SpeechSegment &(PyClass::*)() const>(
              &PyClass::Front),
          kFrontDoc)
      .def(
          "front_of",
          static_cast<const SpeechSegment &(PyClass::*)(const OnlineStream *)
                           const>(&PyClass::Front),
          py::arg("stream"), kFrontOfDoc,
          py::call_guard<py::gil_scoped_release>())
      .def_property_readonly(
          "current_segment",
          static_cast<SpeechSegment (PyClass::*)() const>(
              &PyClass::CurrentSpeechSegment))
      .def(
          "current_segment_of",
          static_cast<SpeechSegment (PyClass::*)(const OnlineStream *) const>(
              &PyClass::CurrentSpeechSegment),
          py::arg("stream"), kCurrentSegmentOfDoc,
          py::call_guard<py::gil_scoped_release>());
}

}  // namespace sherpa_onnx
