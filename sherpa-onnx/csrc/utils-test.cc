// sherpa-onnx/csrc/utils-test.cc
//
// Copyright (c)  2026  Xiaomi Corporation
#include <vector>

#include "gtest/gtest.h"
#include "kaldi-hmm-gmm/csrc/eigen.h"
#include "sherpa-onnx/csrc/utils.h"

namespace sherpa_onnx {

TEST(PadFeatures, EdgeReplication) {
  std::vector<float> feats = {1, 1, 2, 2, 3, 3};  // T=3 rows of feat_dim=2

  auto out = PadFeatures(feats, 3, 2, 2, 2);

  // rows read frames 0 0 0 | 1 | 2 2 2 (clamped to [0, T-1])
  khg::FloatMatrix want(7, 2);
  want << 1, 1, 1, 1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 3;
  EXPECT_TRUE(out.isApprox(want, 0.0f));
}

TEST(PadFeatures, NoPadding) {
  std::vector<float> feats = {1, 2, 3};

  khg::FloatMatrix want(3, 1);
  want << 1, 2, 3;
  EXPECT_TRUE(PadFeatures(feats, 3, 1, 0, 0).isApprox(want, 0.0f));
}

TEST(PadFeatures, SingleRow) {
  std::vector<float> feats = {5, 6};  // T=1 row of feat_dim=2

  auto out = PadFeatures(feats, 1, 2, 1, 2);

  // every window row repeats the only row
  khg::FloatMatrix want(4, 2);
  want << 5, 6, 5, 6, 5, 6, 5, 6;
  EXPECT_TRUE(out.isApprox(want, 0.0f));
}

TEST(PadIvector, RepeatsOverRows) {
  khg::FloatVector ivector(3);
  ivector << 9, 9, 9;

  auto out = PadIvector(ivector, 3);

  khg::FloatMatrix want(3, 3);
  want << 9, 9, 9, 9, 9, 9, 9, 9, 9;
  EXPECT_TRUE(out.isApprox(want, 0.0f));
}

}  // namespace sherpa_onnx
