// sherpa-onnx/csrc/offline-model-config-test.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-model-config.h"

#include "gtest/gtest.h"

namespace sherpa_onnx {
namespace {

OfflineModelConfig MakeModelConfig() {
  OfflineModelConfig config;
  // Validate() only checks that the model files exist.
  config.tdnn.model = __FILE__;
  return config;
}

TEST(OfflineModelConfig, TokensFile) {
  OfflineModelConfig config = MakeModelConfig();
  config.tokens = __FILE__;
  EXPECT_TRUE(config.Validate());

  config.tokens = __FILE__ ".missing";
  EXPECT_FALSE(config.Validate());
}

TEST(OfflineModelConfig, TokensBuf) {
  OfflineModelConfig config = MakeModelConfig();
  config.tokens_buf = "<eps> 0\nN 1\n";
  EXPECT_TRUE(config.Validate());
}

TEST(OfflineModelConfig, TokensBufAndTokensFile) {
  OfflineModelConfig config = MakeModelConfig();
  config.tokens = __FILE__;
  config.tokens_buf = "<eps> 0\nN 1\n";
  EXPECT_FALSE(config.Validate());
}

TEST(OfflineModelConfig, TokensBufAllowsMissingTokensPath) {
  OfflineModelConfig config = MakeModelConfig();
  config.tokens = __FILE__ ".missing";
  config.tokens_buf = "<eps> 0\nN 1\n";
  EXPECT_TRUE(config.Validate());
}

}  // namespace
}  // namespace sherpa_onnx
