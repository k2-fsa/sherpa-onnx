// sherpa-onnx/csrc/kaldi-stream-state.cc
//
// Copyright (c)  2026  Xiaomi Corporation
#include "sherpa-onnx/csrc/kaldi-stream-state.h"

#include <algorithm>
#include <stdexcept>

namespace sherpa_onnx {

khg::FloatMatrix KaldiIvectorHistory::GetWindow(
    const khg::FloatVector &ivector, int32_t chunk_size,
    int32_t right_context, int32_t start, int32_t num_frames) {
  history_.push_back(ivector);
  // Negative times all belong to the first chunk. For nonnegative times,
  // Round(t, chunk_size) is first requested by the chunk whose new input
  // range contains that time (nnet-compile-looped.cc).
  auto owner = [=](int32_t t) {
    if (t < 0) {
      return 0;
    }
    int32_t rounded = t / chunk_size * chunk_size;
    return rounded < chunk_size + right_context
               ? 0
               : (rounded - right_context) / chunk_size;
  };
  int32_t first_needed = owner(start);
  while (first_chunk_ < first_needed) {
    history_.pop_front();
    ++first_chunk_;
  }
  khg::FloatMatrix ans(num_frames, ivector.size());
  for (int32_t i = 0; i != num_frames; ++i) {
    ans.row(i) = history_.at(owner(start + i) - first_chunk_).transpose();
  }
  return ans;
}

int32_t GetChunkSize(int32_t frames_per_chunk, int32_t network_modulus,
                     int32_t factor) {
  if (frames_per_chunk < 1 || network_modulus < 1 || factor < 1) {
    throw std::invalid_argument(
        "frames_per_chunk, modulus and frame_subsampling_factor "
        "must be positive");
  }
  int32_t chunk = frames_per_chunk;
  while (chunk % network_modulus != 0 || chunk % factor != 0) {
    ++chunk;
  }
  return chunk;
}

int32_t DecodableRowsReady(int32_t num_frames_ready, bool flushed,
                           int32_t chunk_size, int32_t right_context,
                           int32_t factor) {
  if (num_frames_ready == 0) {
    return 0;
  }
  if (flushed) {
    return (num_frames_ready + factor - 1) / factor;
  }
  int32_t chunks = std::max(0, num_frames_ready - right_context) / chunk_size;
  return chunks * chunk_size / factor;
}

}  // namespace sherpa_onnx
