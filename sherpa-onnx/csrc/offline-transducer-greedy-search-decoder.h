// sherpa-onnx/csrc/offline-transducer-greedy-search-decoder.h
//
// Copyright (c)  2023  Xiaomi Corporation

#ifndef SHERPA_ONNX_CSRC_OFFLINE_TRANSDUCER_GREEDY_SEARCH_DECODER_H_
#define SHERPA_ONNX_CSRC_OFFLINE_TRANSDUCER_GREEDY_SEARCH_DECODER_H_

#include <cstdint>
#include <vector>

#include "sherpa-onnx/csrc/offline-transducer-decoder.h"
#include "sherpa-onnx/csrc/offline-transducer-model.h"

namespace sherpa_onnx {

// Checks that the joiner output tensor has the layout assumed by
// OfflineTransducerGreedySearchDecoder::Decode(): `num_frames` rows of
// `vocab_size` logits, stored contiguously in row-major order.
//
// `vocab_size` comes from the `vocab_size` entry of the decoder.onnx custom
// metadata, while the joiner output width comes from joiner.onnx. A model
// pack whose decoder metadata claims a larger vocab_size than the joiner
// actually emits would otherwise make Decode() read and write past the end
// of the joiner output buffer (see
// https://github.com/k2-fsa/sherpa-onnx/issues/3983).
//
// Returns false when the shape is inconsistent with `vocab_size` (including
// a non-positive vocab_size), so that callers can fail with a clear error
// instead of decoding over out-of-bounds memory.
bool IsJoinerOutputShapeValid(const std::vector<int64_t> &shape,
                              int32_t num_frames, int32_t vocab_size);

class OfflineTransducerGreedySearchDecoder : public OfflineTransducerDecoder {
 public:
  OfflineTransducerGreedySearchDecoder(OfflineTransducerModel *model,
                                       int32_t unk_id,
                                       float blank_penalty)
      : model_(model), unk_id_(unk_id), blank_penalty_(blank_penalty) {}

  std::vector<OfflineTransducerDecoderResult> Decode(
      Ort::Value encoder_out, Ort::Value encoder_out_length,
      OfflineStream **ss = nullptr, int32_t n = 0) override;

 private:
  OfflineTransducerModel *model_;  // Not owned
  int32_t unk_id_;
  float blank_penalty_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_TRANSDUCER_GREEDY_SEARCH_DECODER_H_
