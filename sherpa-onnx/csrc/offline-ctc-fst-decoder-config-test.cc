// sherpa-onnx/csrc/offline-ctc-fst-decoder-config-test.cc
//
// Copyright (c)  2026  Bill Sun

#include "sherpa-onnx/csrc/offline-ctc-fst-decoder-config.h"

#include "gtest/gtest.h"
#include "kaldi-decoder/csrc/faster-decoder.h"

namespace sherpa_onnx {

TEST(OfflineCtcFstDecoderConfig, DefaultIsValid) {
  OfflineCtcFstDecoderConfig config;
  EXPECT_TRUE(config.Validate());
}

TEST(OfflineCtcFstDecoderConfig, MaxActiveMustExceedMinActive) {
  // kaldi_decoder::FasterDecoder throws for these values, so Validate()
  // has to reject them first.
  int32_t min_active = kaldi_decoder::FasterDecoderOptions().min_active;

  OfflineCtcFstDecoderConfig config;
  for (int32_t max_active : {-1, 0, 1, min_active}) {
    config.max_active = max_active;
    EXPECT_FALSE(config.Validate()) << "max_active: " << max_active;
  }

  config.max_active = min_active + 1;
  EXPECT_TRUE(config.Validate());
}

}  // namespace sherpa_onnx
