// sherpa-onnx/csrc/offline-recognizer-config-test.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "gtest/gtest.h"
#include "sherpa-onnx/csrc/offline-recognizer.h"

namespace sherpa_onnx {

TEST(OfflineRecognizerConfig, SamplingRateMustBePositive) {
  // Any existing files will do; Validate() only checks that they exist.
  OfflineRecognizerConfig config;
  config.model_config.tokens = __FILE__;
  config.model_config.tdnn.model = __FILE__;
  EXPECT_TRUE(config.Validate());

  // The feature extractor throws for these values, so Validate()
  // has to reject them first.
  for (int32_t sampling_rate : {0, -1}) {
    config.feat_config.sampling_rate = sampling_rate;
    EXPECT_FALSE(config.Validate()) << "sampling_rate: " << sampling_rate;
  }

  config.feat_config.sampling_rate = 8000;
  EXPECT_TRUE(config.Validate());
}

}  // namespace sherpa_onnx
