// sherpa-onnx/csrc/vad-model-config-test.cc
//
// Copyright (c)  2026  Rohit Mehta

#include "sherpa-onnx/csrc/vad-model-config.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>

#include "gtest/gtest.h"

namespace sherpa_onnx {

// Validate() only checks that the model file exists, so an empty file is
// enough.
class VadModelConfigTest : public ::testing::Test {
 protected:
  void SetUp() override {
    model_ = ::testing::TempDir() + "vad-model-config-test.onnx";
    std::ofstream os(model_);
    ASSERT_TRUE(os.good());
  }

  void TearDown() override { std::remove(model_.c_str()); }

  std::string model_;
};

TEST_F(VadModelConfigTest, SileroWindowSize) {
  VadModelConfig config;
  config.silero_vad.model = model_;
  EXPECT_TRUE(config.Validate());

  for (int32_t window_size : {-1, 0}) {
    config.silero_vad.window_size = window_size;
    EXPECT_FALSE(config.Validate()) << "window_size: " << window_size;
  }
}

TEST_F(VadModelConfigTest, TenWindowSize) {
  VadModelConfig config;
  config.ten_vad.model = model_;
  EXPECT_TRUE(config.Validate());

  for (int32_t window_size : {-1, 0, 769}) {
    config.ten_vad.window_size = window_size;
    EXPECT_FALSE(config.Validate()) << "window_size: " << window_size;
  }

  for (int32_t window_size : {1, 160, 768}) {
    config.ten_vad.window_size = window_size;
    EXPECT_TRUE(config.Validate()) << "window_size: " << window_size;
  }
}

}  // namespace sherpa_onnx
