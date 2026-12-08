// sherpa-onnx/csrc/offline-tts-kitten-impl-test.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-tts-kitten-impl.h"

#include <cstdint>
#include <vector>

#include "gtest/gtest.h"

namespace sherpa_onnx {

TEST(OfflineTtsKittenImpl, TrailingPunctuationWithoutPadAfterEnd) {
  // Wrapped as [start_id(0), ..., end_id(0)]
  std::vector<int64_t> already_present = {0, 50, 83, 4, 0};
  OfflineTtsKittenImpl::EnsureTrailingPunctuation(&already_present, 4, false);
  EXPECT_EQ(already_present, (std::vector<int64_t>{0, 50, 83, 4, 0}));

  std::vector<int64_t> missing = {0, 50, 83, 0};
  OfflineTtsKittenImpl::EnsureTrailingPunctuation(&missing, 4, false);
  EXPECT_EQ(missing, (std::vector<int64_t>{0, 50, 83, 4, 0}));
}

TEST(OfflineTtsKittenImpl, TrailingPunctuationWithPadAfterEnd) {
  // Kitten v0.8 layout: [start_id(0), ..., end_id(10), pad_id(0)]
  std::vector<int64_t> already_present = {0, 50, 83, 4, 10, 0};
  OfflineTtsKittenImpl::EnsureTrailingPunctuation(&already_present, 4, true);
  EXPECT_EQ(already_present, (std::vector<int64_t>{0, 50, 83, 4, 10, 0}));

  std::vector<int64_t> missing = {0, 50, 83, 10, 0};
  OfflineTtsKittenImpl::EnsureTrailingPunctuation(&missing, 4, true);
  EXPECT_EQ(missing, (std::vector<int64_t>{0, 50, 83, 4, 10, 0}));
}

TEST(OfflineTtsKittenImpl, TrailingPunctuationEdgeCases) {
  // Empty inner sequence should still insert before suffix even if punct_id
  // equals start_id.
  std::vector<int64_t> empty_inner = {0, 10, 0};
  OfflineTtsKittenImpl::EnsureTrailingPunctuation(&empty_inner, 0, true);
  EXPECT_EQ(empty_inner, (std::vector<int64_t>{0, 0, 10, 0}));

  // Malformed sequences shorter than or equal to the suffix are ignored safely.
  std::vector<int64_t> too_short = {10, 0};
  OfflineTtsKittenImpl::EnsureTrailingPunctuation(&too_short, 4, true);
  EXPECT_EQ(too_short, (std::vector<int64_t>{10, 0}));
}

}  // namespace sherpa_onnx
