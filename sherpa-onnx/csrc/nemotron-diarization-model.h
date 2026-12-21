// sherpa-onnx/csrc/nemotron-diarization-model.h
//
// Copyright (c)  2026  Xiaomi Corporation
// Copyright (c)  2026  Pingfeng Luo

#ifndef SHERPA_ONNX_CSRC_NEMOTRON_DIARIZATION_MODEL_H_
#define SHERPA_ONNX_CSRC_NEMOTRON_DIARIZATION_MODEL_H_

#include <cstdint>
#include <vector>

#include "onnxruntime_cxx_api.h"  // NOLINT
#include "sherpa-onnx/csrc/nemotron-diarization.h"
#include "sherpa-onnx/csrc/online-speaker-diarization.h"

namespace sherpa_onnx {

class NemotronDiarizationModel {
 public:
  explicit NemotronDiarizationModel(
      const OnlineSpeakerDiarizationConfig &config);

  template <typename Manager>
  NemotronDiarizationModel(Manager *mgr,
                           const OnlineSpeakerDiarizationConfig &config);

  void RunChunk(nemotron_diarization::SpeakerCache *cache,
                const nemotron_diarization::Chunk &chunk,
                std::vector<float> window, std::vector<uint8_t> *output) const;

 private:
  void CheckModel(bool debug);

  Ort::Env env_{ORT_LOGGING_LEVEL_ERROR};
  mutable Ort::Session session_{nullptr};
  float activity_logit_threshold_ = 0;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_NEMOTRON_DIARIZATION_MODEL_H_
