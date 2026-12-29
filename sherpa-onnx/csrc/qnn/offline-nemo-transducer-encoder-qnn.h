// sherpa-onnx/csrc/qnn/offline-nemo-transducer-encoder-qnn.h
//
// Copyright (c)  2026  Xiaomi Corporation
#ifndef SHERPA_ONNX_CSRC_QNN_OFFLINE_NEMO_TRANSDUCER_ENCODER_QNN_H_
#define SHERPA_ONNX_CSRC_QNN_OFFLINE_NEMO_TRANSDUCER_ENCODER_QNN_H_

#include <cstdint>
#include <memory>
#include <vector>

#include "sherpa-onnx/csrc/offline-model-config.h"

namespace sherpa_onnx {

// The encoder of a NeMo transducer as a QNN context binary. The decoder and
// the joiner stay in ONNX; see OfflineTransducerNeMoModel.
//
// The binary is encoder.onnx compiled for a fixed number of frames T:
//  - inputs: audio_signal (1, feat_dim, T) and length (1,)
//  - outputs: the encoder output (1, encoder_dim, T / subsampling_factor) and
//    the number of its valid frames (1,)
class OfflineNeMoTransducerEncoderQnn {
 public:
  explicit OfflineNeMoTransducerEncoderQnn(const OfflineModelConfig &config);
  ~OfflineNeMoTransducerEncoderQnn();

  /** Encode one utterance of any length.
   *
   * The graph takes a fixed number of frames. Longer input is encoded in
   * overlapping windows, and only frames with context on both sides are kept.
   *
   * @param features  Row-major (num_frames, feat_dim).
   * @param num_frames  Number of feature frames.
   *
   * @return Row-major (encoder_dim, num_output_frames).
   */
  std::vector<float> Run(const float *features, int32_t num_frames) const;

  int32_t FeatureDim() const;
  int32_t EncoderDim() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_QNN_OFFLINE_NEMO_TRANSDUCER_ENCODER_QNN_H_
