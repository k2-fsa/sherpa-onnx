// sherpa-onnx/python/csrc/vad-model.cc
//
// Copyright (c)  2023  Xiaomi Corporation

#include "sherpa-onnx/python/csrc/vad-model.h"

#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/vad-model.h"

namespace sherpa_onnx {

namespace {

// Keep the original stateful Python API while the core model takes explicit
// per-stream state. Each Python VadModel owns its own state and model.
class PyVadModel {
 public:
  explicit PyVadModel(std::unique_ptr<VadModel> model)
      : model_(std::move(model)) {}

  void Reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    state_ = VadModelState{};
  }

  bool IsSpeech(const std::vector<float> &samples) {
    std::lock_guard<std::mutex> lock(mutex_);
    return model_->IsSpeech(samples.data(), samples.size(), &state_);
  }

  int32_t WindowSize() const { return model_->WindowSize(); }
  int32_t MinSilenceDurationSamples() const {
    return model_->MinSilenceDurationSamples();
  }
  int32_t MinSpeechDurationSamples() const {
    return model_->MinSpeechDurationSamples();
  }

 private:
  std::unique_ptr<VadModel> model_;
  VadModelState state_;
  std::mutex mutex_;
};

}  // namespace

void PybindVadModel(py::module *m) {
  using PyClass = PyVadModel;
  py::class_<PyClass>(*m, "VadModel")
      .def_static(
          "create",
          [](const VadModelConfig &config) {
            auto model = VadModel::Create(config);
            return model ? std::make_unique<PyClass>(std::move(model))
                         : nullptr;
          },
          py::arg("config"), py::call_guard<py::gil_scoped_release>())
      .def("reset", &PyClass::Reset, py::call_guard<py::gil_scoped_release>())
      .def("is_speech", &PyClass::IsSpeech, py::arg("samples"),
           py::call_guard<py::gil_scoped_release>())
      .def("window_size", &PyClass::WindowSize,
           py::call_guard<py::gil_scoped_release>())
      .def("min_silence_duration_samples", &PyClass::MinSilenceDurationSamples,
           py::call_guard<py::gil_scoped_release>())
      .def("min_speech_duration_samples", &PyClass::MinSpeechDurationSamples,
           py::call_guard<py::gil_scoped_release>());
}

}  // namespace sherpa_onnx
