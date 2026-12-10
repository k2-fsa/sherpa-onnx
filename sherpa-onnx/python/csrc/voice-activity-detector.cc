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
    the loaded model rate returned by ``sample_rate``.
)doc";

static constexpr const char *kIsSpeechDetectedDoc = R"doc(
Return True if speech is currently being detected.
)doc";

static constexpr const char *kEmptyDoc = R"doc(
Return True if there are no queued speech segments.
)doc";

static constexpr const char *kFrontDoc = R"doc(
Return an owned copy of the first queued speech segment.

Logs a warning and returns a segment with start == -1 and empty samples
if the queue is empty.
)doc";

static constexpr const char *kPopDoc = R"doc(
Remove the first queued speech segment.

Does nothing if the queue is empty.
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

At the end of input, call ``flush(stream)`` to finish input, process remaining
windows, and finalize the last speech segment.
Only pass a stream to the detector that created it; passing None, an ASR
stream, or another detector's stream raises ValueError.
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

Does nothing if the queue is empty.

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
Return an owned copy of the first queued speech segment of the stream.

Logs a warning and returns a segment with start == -1 and empty samples
if the queue is empty.
The copy
remains valid after popping, clearing, resetting, or destroying the stream.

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
Finish input, process remaining windows, and finalize the last speech segment.

Calls ``stream.input_finished()`` internally. Further audio is ignored with a
warning until ``reset(stream)`` is called. Drain the queued segments afterward.

Args:
  stream:
    A stream returned by ``create_stream()``.
)doc";

void PybindVoiceActivityDetector(py::module *m) {
  PybindSpeechSegment(m);
  using PyClass = VoiceActivityDetector;
  py::class_<PyClass>(*m, "VoiceActivityDetector",
                      R"(
1. The front property returns a segment with start == -1 and empty samples
   when the queue is empty. Calling pop() on an empty queue does nothing.
2. Segment accessors return owned copies. Their samples remain valid after
   popping, clearing, resetting, or destroying the detector or stream
3. When speech is detected, the method is_speech_detected() return True, you can
   use the property current_segment to get the speech samples since
   is_speech_detected() returns true
4. When is_speech_detected() is changed from True to False, the method
   empty() returns False.
5. create_stream() serves several audio inputs with one model: each stream keeps
   its own state. Feed a stream with stream.accept_waveform(sample_rate, samples),
   drive it with is_ready(stream)/process(stream), and read its segments with
   empty(stream)/front_of(stream)/pop(stream). Streams of one detector can be
   processed from different threads. Each stream must be passed to the detector
   that created it. Call flush(stream) at the end of input, then drain queued
   segments. Further audio is ignored with a warning until reset(stream).
6. sample_rate returns the rate read from the VAD model metadata, or 16000 Hz
   when the metadata does not include a sample_rate entry.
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
      .def_property_readonly("sample_rate", &PyClass::SampleRate,
                             "Sample rate used internally by the VAD model.")
      .def("create_stream", &PyClass::CreateStream, kCreateStreamDoc,
           py::call_guard<py::gil_scoped_release>())
      .def("is_ready", &PyClass::IsReady, py::arg("stream"), kIsReadyDoc,
           py::call_guard<py::gil_scoped_release>())
      .def("process", &PyClass::Process, py::arg("stream"), kProcessDoc,
           py::call_guard<py::gil_scoped_release>())
      .def("empty", static_cast<bool (PyClass::*)() const>(&PyClass::Empty),
           kEmptyDoc, py::call_guard<py::gil_scoped_release>())
      .def("empty",
           static_cast<bool (PyClass::*)(const OnlineStream *) const>(
               &PyClass::Empty),
           py::arg("stream"), kEmptyStreamDoc,
           py::call_guard<py::gil_scoped_release>())
      .def("pop", static_cast<void (PyClass::*)()>(&PyClass::Pop), kPopDoc,
           py::call_guard<py::gil_scoped_release>())
      .def("pop",
           static_cast<void (PyClass::*)(const OnlineStream *)>(&PyClass::Pop),
           py::arg("stream"), kPopStreamDoc,
           py::call_guard<py::gil_scoped_release>())
      .def("clear", static_cast<void (PyClass::*)()>(&PyClass::Clear),
           kClearDoc, py::call_guard<py::gil_scoped_release>())
      .def("clear",
           static_cast<void (PyClass::*)(const OnlineStream *) const>(
               &PyClass::Clear),
           py::arg("stream"), kClearStreamDoc,
           py::call_guard<py::gil_scoped_release>())
      .def("is_speech_detected",
           static_cast<bool (PyClass::*)() const>(&PyClass::IsSpeechDetected),
           kIsSpeechDetectedDoc, py::call_guard<py::gil_scoped_release>())
      .def("is_speech_detected",
           static_cast<bool (PyClass::*)(const OnlineStream *) const>(
               &PyClass::IsSpeechDetected),
           py::arg("stream"), kIsSpeechDetectedStreamDoc,
           py::call_guard<py::gil_scoped_release>())
      .def("reset", static_cast<void (PyClass::*)() const>(&PyClass::Reset),
           kResetDoc, py::call_guard<py::gil_scoped_release>())
      .def("reset",
           static_cast<void (PyClass::*)(const OnlineStream *) const>(
               &PyClass::Reset),
           py::arg("stream"), kResetStreamDoc,
           py::call_guard<py::gil_scoped_release>())
      .def("flush", static_cast<void (PyClass::*)() const>(&PyClass::Flush),
           kFlushDoc, py::call_guard<py::gil_scoped_release>())
      .def("flush",
           static_cast<void (PyClass::*)(const OnlineStream *) const>(
               &PyClass::Flush),
           py::arg("stream"), kFlushStreamDoc,
           py::call_guard<py::gil_scoped_release>())
      .def_property_readonly(
          "front",
          [](const PyClass &self) -> SpeechSegment { return self.Front(); },
          kFrontDoc)
      .def(
          "front_of",
          [](const PyClass &self, const OnlineStream *stream) -> SpeechSegment {
            return self.Front(stream);
          },
          py::arg("stream"), kFrontOfDoc,
          py::call_guard<py::gil_scoped_release>())
      .def_property_readonly("current_segment",
                             static_cast<SpeechSegment (PyClass::*)() const>(
                                 &PyClass::CurrentSpeechSegment))
      .def("current_segment_of",
           static_cast<SpeechSegment (PyClass::*)(const OnlineStream *) const>(
               &PyClass::CurrentSpeechSegment),
           py::arg("stream"), kCurrentSegmentOfDoc,
           py::call_guard<py::gil_scoped_release>());
}

}  // namespace sherpa_onnx
