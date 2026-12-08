// sherpa-onnx/csrc/kaldi-stream-state.cc
//
// Copyright (c)  2026  Xiaomi Corporation
#include "sherpa-onnx/csrc/kaldi-stream-state.h"

#include <algorithm>
#include <stdexcept>

namespace sherpa_onnx {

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
