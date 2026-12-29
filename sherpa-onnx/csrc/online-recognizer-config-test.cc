// sherpa-onnx/csrc/online-recognizer-config-test.cc
//
// Copyright (c)  2026  hulkbig

#include "gtest/gtest.h"
#include "sherpa-onnx/csrc/online-recognizer.h"

namespace sherpa_onnx {
namespace {

TEST(OnlineRecognizerConfig, HotwordsRequireModifiedBeamSearch) {
  OnlineRecognizerConfig config;
  // Validate() checks that the model files exist without loading them.
  config.model_config.transducer.encoder = __FILE__;
  config.model_config.transducer.decoder = __FILE__;
  config.model_config.transducer.joiner = __FILE__;
  config.model_config.tokens = __FILE__;

  config.decoding_method = "greedy_search";
  ASSERT_TRUE(config.Validate());

  config.hotwords_file = __FILE__;
  EXPECT_FALSE(config.Validate());

  config.hotwords_file.clear();
  config.hotwords_buf = "A B\n";
  EXPECT_FALSE(config.Validate());

  config.decoding_method = "modified_beam_search";
  EXPECT_TRUE(config.Validate());

  // The buffer takes precedence over a stale file path.
  config.hotwords_file = __FILE__ ".missing";
  EXPECT_TRUE(config.Validate());
  config.hotwords_buf.clear();
  EXPECT_FALSE(config.Validate());
}

}  // namespace
}  // namespace sherpa_onnx
