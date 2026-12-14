// sherpa-onnx/csrc/kaldi-ivector.cc
//
// Copyright (c)  2026  Xiaomi Corporation
#include "sherpa-onnx/csrc/kaldi-ivector.h"

namespace sherpa_onnx {

KaldiIvectorExtractorEngine::KaldiIvectorExtractorEngine(
    const khg::OnlineIvectorExtractorConfig &config,
    const khg::IvectorExtractor &extractor, const khg::DiagGmm &ubm)
    : extractor_(config, extractor, ubm) {}

khg::FloatVector KaldiIvectorExtractorEngine::Compute(const float *feats,
                                                      int32_t num_frames,
                                                      int32_t feat_dim) {
  extractor_.Reset();
  if (num_frames > 0) {
    extractor_.AcceptFeatures(
        Eigen::Map<const khg::FloatMatrix>(feats, num_frames, feat_dim));
  }
  extractor_.Flush();
  return extractor_.LatestIvector().cast<float>();
}

}  // namespace sherpa_onnx
