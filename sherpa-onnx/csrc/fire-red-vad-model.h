// sherpa-onnx/csrc/fire-red-vad-model.h
// Copyright (c) 2026 Xiaomi Corporation
#ifndef SHERPA_ONNX_CSRC_FIRE_RED_VAD_MODEL_H_
#define SHERPA_ONNX_CSRC_FIRE_RED_VAD_MODEL_H_

#include <memory>

#include "sherpa-onnx/csrc/vad-model.h"

namespace sherpa_onnx {

class FireRedVadModel : public VadModel {
 public:
  explicit FireRedVadModel(const VadModelConfig &config);

  template <typename Manager>
  FireRedVadModel(Manager *mgr, const VadModelConfig &config);

  ~FireRedVadModel() override;

  bool IsSpeech(const float *samples, int32_t n, VadModelState *state) override;

  float Compute(const float *samples, int32_t n, VadModelState *state) override;

  int32_t WindowSize() const override;

  int32_t SampleRate() const override;

  int32_t WindowShift() const override;

  int32_t MinSilenceDurationSamples() const override;

  int32_t MinSpeechDurationSamples() const override;

  void SetMinSilenceDuration(float s) override;

  void SetThreshold(float threshold) override;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_FIRE_RED_VAD_MODEL_H_
