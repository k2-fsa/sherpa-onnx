// sherpa-onnx/csrc/kaldi-stream-state.h
//
// Copyright (c)  2026  Xiaomi Corporation
#ifndef SHERPA_ONNX_CSRC_KALDI_STREAM_STATE_H_
#define SHERPA_ONNX_CSRC_KALDI_STREAM_STATE_H_

#include <cstdint>
#include <deque>
#include <memory>
#include <unordered_set>

#include "kaldi-decoder/csrc/decodable-matrix.h"
#include "kaldi-decoder/csrc/lattice-faster-online-decoder.h"
#include "kaldi-hmm-gmm/csrc/online-ivector-feature.h"
#include "onnxruntime_cxx_api.h"  // NOLINT
#include "sherpa-onnx/csrc/kaldi-decoder.h"

namespace sherpa_onnx {

// kaldi's GetChunkSize (nnet-compile-looped.cc): the smallest chunk
// >= frames_per_chunk that is a multiple of the network's modulus and
// of the subsampling factor.
int32_t GetChunkSize(int32_t frames_per_chunk, int32_t network_modulus,
                     int32_t factor);

// Model rows the decoder may read: complete chunks while the input is
// live; every row after the flush.
int32_t DecodableRowsReady(int32_t num_frames_ready, bool flushed,
                           int32_t chunk_size, int32_t right_context,
                           int32_t factor);

// Reconstruct the per-frame i-vector input of Kaldi's looped computation.
// A rounded i-vector time keeps the estimate from the first chunk needing it.
class KaldiIvectorHistory {
 public:
  khg::FloatMatrix GetWindow(const khg::FloatVector &ivector,
                            int32_t chunk_size, int32_t right_context,
                            int32_t start, int32_t num_frames);

 private:
  std::deque<khg::FloatVector> history_;
  int32_t first_chunk_ = 0;
};

// Per-stream state of one streaming kaldi nnet3 utterance: the engines
// and cursors driven by OnlineRecognizerKaldiImpl.  One stream is
// driven by one thread at a time; different streams may decode
// concurrently.
struct KaldiStreamState {
  // engines
  std::unique_ptr<khg::OnlineIvectorFeature> ivector;
  std::unique_ptr<khg::OnlineSilenceWeighting> silence;
  std::unique_ptr<kaldi_decoder::LatticeFasterOnlineDecoder> decoder;
  std::unique_ptr<kaldi_decoder::DecodableMatrixMappedOffset> decodable;
  Ort::Value am_state = Ort::Value(nullptr);  // recurrent nets
  KaldiIvectorHistory ivector_history;

  // resolved once per utterance
  KaldiDecodeOptions opts;
  int32_t feat_dim = 0;
  int32_t factor = 1;
  int32_t chunk_size = 0;
  int32_t pad_left = 0;
  int32_t right_context = 0;
  std::unordered_set<int32_t> silence_phones;

  // cursors
  int32_t num_chunks = 0;
  int32_t num_rows_decoded = 0;
  int32_t num_iv_fed = 0;
  bool started = false;
  bool ivector_finished = false;
  bool finalized = false;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_KALDI_STREAM_STATE_H_
