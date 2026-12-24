// sherpa-onnx/csrc/features-test.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/features.h"

#include "gtest/gtest.h"

namespace sherpa_onnx {

TEST(FeatureExtractorConfig, ValidateFeatureDim) {
  FeatureExtractorConfig config;
  EXPECT_TRUE(config.Validate());

  for (int32_t feature_dim : {-1, 0, 2}) {
    config.feature_dim = feature_dim;
    EXPECT_FALSE(config.Validate()) << feature_dim;
  }

  config.feature_dim = 3;
  EXPECT_TRUE(config.Validate());
}

}  // namespace sherpa_onnx
