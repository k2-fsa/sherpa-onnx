// sherpa-onnx/csrc/fire-red-vad-model-config.h
// Copyright (c) 2026 Xiaomi Corporation
#ifndef SHERPA_ONNX_CSRC_FIRE_RED_VAD_MODEL_CONFIG_H_
#define SHERPA_ONNX_CSRC_FIRE_RED_VAD_MODEL_CONFIG_H_

#include <string>

#include "sherpa-onnx/csrc/parse-options.h"

namespace sherpa_onnx {

struct FireRedVadModelConfig {
  std::string model;
  float threshold = 0.5f;
  float min_silence_duration = 0.25f;
  float min_speech_duration = 0.25f;
  float max_speech_duration = 20.0f;

  void Register(ParseOptions *po);

  bool Validate() const;

  template <typename Manager>
  bool Validate(Manager *mgr) const;

  std::string ToString() const;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_FIRE_RED_VAD_MODEL_CONFIG_H_
