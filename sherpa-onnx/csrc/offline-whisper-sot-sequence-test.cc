// sherpa-onnx/csrc/offline-whisper-sot-sequence-test.cc
//
// Copyright (c)  2027  Yash Nimde

#include "sherpa-onnx/csrc/offline-whisper-sot-sequence.h"

#include <vector>

#include "gtest/gtest.h"

namespace sherpa_onnx {

TEST(IsValidWhisperSotSequence, MultilingualNeedsLanguageAndTask) {
  EXPECT_TRUE(IsValidWhisperSotSequence({50258, 50259, 50359}, true));
  EXPECT_TRUE(IsValidWhisperSotSequence({50258, 50259, 50359, 50363}, true));
  EXPECT_FALSE(IsValidWhisperSotSequence({50258, 50259}, true));
  EXPECT_FALSE(IsValidWhisperSotSequence({50258}, true));
  EXPECT_FALSE(IsValidWhisperSotSequence({}, true));
}

TEST(IsValidWhisperSotSequence, EnglishOnlyNeedsSot) {
  EXPECT_TRUE(IsValidWhisperSotSequence({50257}, false));
  EXPECT_FALSE(IsValidWhisperSotSequence({}, false));
}

}  // namespace sherpa_onnx
