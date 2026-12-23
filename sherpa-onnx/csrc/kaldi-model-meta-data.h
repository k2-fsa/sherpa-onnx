// sherpa-onnx/csrc/kaldi-model-meta-data.h
//
// Copyright (c)  2026  Xiaomi Corporation
#ifndef SHERPA_ONNX_CSRC_KALDI_MODEL_META_DATA_H_
#define SHERPA_ONNX_CSRC_KALDI_MODEL_META_DATA_H_

#include <cstdint>
#include <string>

#include "sherpa-onnx/csrc/features.h"

namespace sherpa_onnx {

// Metadata of an exported kaldi nnet3 ONNX model (the model dir layout
// produced by scripts/vosk): the ONNX metadata_props, the decode
// options of conf/model.conf and the MFCC options of conf/mfcc.conf.
// Parsed once by KaldiModel (kaldi-model.cc) at construction.
struct KaldiModelMetaData {
  // ---- from the ONNX metadata_props (am/final.onnx) ----
  int32_t sample_rate = 16000;
  int32_t input_dim = 0;       // MFCC dim F
  int32_t ivector_dim = 0;     // per-frame i-vector dim S
  int32_t num_pdfs = 0;        // output width of log_probs
  int32_t frame_subsampling_factor = 1;  // row k anchors at frame k*factor
  int32_t left_context = 0;    // receptive field L (10 ms frames)
  int32_t right_context = 0;   // receptive field R (10 ms frames)
  int32_t recurrent = 0;       // 1 if the net takes/returns a state
  int32_t state_rows = 0;
  int32_t state_dim = 0;
  int32_t modulus = 1;         // kaldi looped computation modulus
  // diagnostics only (printed with --debug)
  std::string decimated_zone;
  std::string compute_ratio;

  // ---- from conf/model.conf (kaldi library defaults when unset) ----
  // --beam / --max-active / --min-active / --lattice-beam
  float beam = 13.0f;
  int32_t max_active = 3000;
  int32_t min_active = 0;
  float lattice_beam = 8.0f;
  // --acoustic-scale (decodable scaling; the ONNX metadata carries a
  // copy but conf/model.conf is what the runtime uses, like the
  // reference recognizer.py)
  float acoustic_scale = 0.1f;
  // --frames-per-chunk: kaldi's looped-decoding chunk size.  Not used
  // by the offline recognizer (one AM call per utterance); kept for a
  // streaming recognizer, which needs it for per-chunk i-vectors.
  int32_t frames_per_chunk = 24;
  // --endpoint.silence-phones: silence phones of the streaming
  // silence weighting (a colon/comma separated phone list).  The
  // other --endpoint.* keys are IGNORED: endpointing is configured
  // by OnlineRecognizerConfig's endpoint rules, like the other
  // online recognizers.
  std::string silence_phones;

  // ---- from conf/mfcc.conf -> the stream's feature extractor ----
  // (is_mfcc is set, so OfflineStream computes the features with
  // knf::OnlineMfcc -- the SAME extractor the reference uses)
  FeatureExtractorConfig feat;

  // Left padding in input frames, rounded up to the subsampling grid.
  int32_t NumLeftPadFrames() const;

  std::string ToString() const;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_KALDI_MODEL_META_DATA_H_
