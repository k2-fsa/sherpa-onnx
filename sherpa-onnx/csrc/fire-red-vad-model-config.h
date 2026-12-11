// sherpa-onnx/csrc/fire-red-vad-model-config.h
// Copyright (c) 2026 Xiaomi Corporation
#ifndef SHERPA_ONNX_CSRC_FIRE_RED_VAD_MODEL_CONFIG_H_
#define SHERPA_ONNX_CSRC_FIRE_RED_VAD_MODEL_CONFIG_H_

#include <string>

#include "sherpa-onnx/csrc/parse-options.h"

namespace sherpa_onnx {

struct FireRedVadModelConfig {
  std::string model;

  // Threshold to classify a frame as speech. A higher threshold requires
  // stronger evidence for speech.
  float threshold = 0.5f;

  // Minimum silence duration required to end a speech segment, in seconds.
  float min_silence_duration = 0.25f;

  // Minimum speech duration required to create a speech segment, in seconds.
  float min_speech_duration = 0.25f;

  // If a speech segment exceeds this duration, the threshold is raised to 0.9
  // until the segment ends, then reset to its configured value. In seconds.
  float max_speech_duration = 20.0f;

  void Register(ParseOptions *po);

  bool Validate() const;

  template <typename Manager>
  bool Validate(Manager *mgr) const;

  std::string ToString() const;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_FIRE_RED_VAD_MODEL_CONFIG_H_
