// sherpa-onnx/csrc/kaldi-ivector.h
//
// Copyright (c)  2026  Xiaomi Corporation
#ifndef SHERPA_ONNX_CSRC_KALDI_IVECTOR_H_
#define SHERPA_ONNX_CSRC_KALDI_IVECTOR_H_

#include <cstdint>

#include "kaldi-hmm-gmm/csrc/diag-gmm.h"
#include "kaldi-hmm-gmm/csrc/eigen.h"
#include "kaldi-hmm-gmm/csrc/ivector-extractor.h"
#include "kaldi-hmm-gmm/csrc/online-ivector-extractor.h"

namespace sherpa_onnx {

// Whole-utterance i-vector engine (offline).
//
// The engine is STATEFUL (it accumulates the utterance's i-vector
// statistics): Compute() resets it first, so an instance may be reused
// for one utterance after another, but never shared by threads.  It
// BORROWS the shared, read-only extractor + UBM owned by KaldiModel;
// the borrowed references must outlive it.
class KaldiIvectorExtractorEngine {
 public:
  KaldiIvectorExtractorEngine(const khg::OnlineIvectorExtractorConfig &config,
                              const khg::IvectorExtractor &extractor,
                              const khg::DiagGmm &ubm);

  /** Accept all feature rows of one utterance and return ONE
   * whole-utterance i-vector.
   *
   * @param feats       num_frames rows of feat_dim MFCC rows.
   * @param num_frames  T.
   * @param feat_dim    F.
   *
   * @return the i-vector (ivector_dim floats), to be repeated
   *         over the T frames of the AM input.
   */
  khg::FloatVector Compute(const float *feats, int32_t num_frames,
                           int32_t feat_dim);

 private:
  khg::OnlineIvectorExtractor extractor_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_KALDI_IVECTOR_H_
