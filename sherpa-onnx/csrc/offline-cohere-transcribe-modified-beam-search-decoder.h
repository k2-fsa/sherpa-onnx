// sherpa-onnx/csrc/offline-cohere-transcribe-modified-beam-search-decoder.h
//
// Copyright (c)  2026  graehl

#ifndef SHERPA_ONNX_CSRC_OFFLINE_COHERE_TRANSCRIBE_MODIFIED_BEAM_SEARCH_DECODER_H_
#define SHERPA_ONNX_CSRC_OFFLINE_COHERE_TRANSCRIBE_MODIFIED_BEAM_SEARCH_DECODER_H_

#include <algorithm>
#include <vector>

#include "sherpa-onnx/csrc/offline-cohere-transcribe-decoder.h"
#include "sherpa-onnx/csrc/offline-cohere-transcribe-model.h"

namespace sherpa_onnx {

class OfflineCohereTranscribeModifiedBeamSearchDecoder
    : public OfflineCohereTranscribeDecoder {
 public:
  OfflineCohereTranscribeModifiedBeamSearchDecoder(
      OfflineCohereTranscribeModel *model, int32_t max_active_paths)
      : model_(model), max_active_paths_(std::max(max_active_paths, 1)) {}

  std::vector<OfflineCohereTranscribeDecoderResult> Decode(
      Ort::Value cross_k, Ort::Value cross_v,
      const std::vector<int64_t> &prompt, int32_t eos,
      int32_t num_feature_frames) override;

 private:
  OfflineCohereTranscribeModel *model_;  // not owned
  int32_t max_active_paths_;
};

}  // namespace sherpa_onnx

// NOLINTNEXTLINE
#endif  // SHERPA_ONNX_CSRC_OFFLINE_COHERE_TRANSCRIBE_MODIFIED_BEAM_SEARCH_DECODER_H_
