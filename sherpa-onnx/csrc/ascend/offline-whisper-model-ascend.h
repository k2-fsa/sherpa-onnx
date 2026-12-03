// sherpa-onnx/csrc/ascend/offline-whisper-model-ascend.h
//
// Copyright (c)  2026  Xiaomi Corporation
#ifndef SHERPA_ONNX_CSRC_ASCEND_OFFLINE_WHISPER_MODEL_ASCEND_H_
#define SHERPA_ONNX_CSRC_ASCEND_OFFLINE_WHISPER_MODEL_ASCEND_H_

#include <cstdint>
#include <memory>
#include <vector>

#include "sherpa-onnx/csrc/offline-model-config.h"
#include "sherpa-onnx/csrc/offline-whisper-decode-params.h"

namespace sherpa_onnx {

class OfflineWhisperModelAscend {
 public:
  ~OfflineWhisperModelAscend();

  explicit OfflineWhisperModelAscend(const OfflineModelConfig &config);

  template <typename Manager>
  OfflineWhisperModelAscend(Manager *mgr, const OfflineModelConfig &config);

  /**
   * @param features A tensor of shape (1, num_frames, feat_dim)
   * @param params   Per-call inputs. Only params.language is used at
   *                 present. language_candidate_ids and
   *                 max_tokens_per_second are ignored.
   */
  OfflineWhisperDecoderResult Run(
    std::vector<float> features,
    const OfflineWhisperDecodeParams &params) const;

  int32_t FeatureDim() const;

  bool IsMultiLingual() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_ASCEND_OFFLINE_WHISPER_MODEL_ASCEND_H_
