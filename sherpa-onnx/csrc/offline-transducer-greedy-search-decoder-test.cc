// sherpa-onnx/csrc/offline-transducer-greedy-search-decoder-test.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-transducer-greedy-search-decoder.h"

#include <cstdint>
#include <vector>

#include "gtest/gtest.h"

namespace sherpa_onnx {
namespace {

TEST(OfflineTransducerGreedySearchDecoder, JoinerOutputShapeValid) {
  // The joiner emits one row of vocab_size logits per frame.
  EXPECT_TRUE(IsJoinerOutputShapeValid({2, 4}, 2, 4));
  EXPECT_TRUE(IsJoinerOutputShapeValid({1, 4}, 1, 4));
  // A trailing singleton dimension does not change the flat layout.
  EXPECT_TRUE(IsJoinerOutputShapeValid({3, 1, 4}, 3, 4));
  // Zero frames to decode: an empty joiner output is consistent,
  // regardless of where the zero dimension sits.
  EXPECT_TRUE(IsJoinerOutputShapeValid({0, 4}, 0, 4));
  EXPECT_TRUE(IsJoinerOutputShapeValid({0, 1, 4}, 0, 4));
  EXPECT_TRUE(IsJoinerOutputShapeValid({1, 0, 4}, 0, 4));
  EXPECT_TRUE(IsJoinerOutputShapeValid({1, 0, 1, 4}, 0, 4));
}

TEST(OfflineTransducerGreedySearchDecoder, JoinerOutputShapeMismatch) {
  // Regression test for https://github.com/k2-fsa/sherpa-onnx/issues/3983:
  // the decoder metadata claims vocab_size 4096 while the joiner emits
  // only 4 logits per frame. Decoding over such a buffer used to read and
  // write out of bounds; it must now be rejected before decoding.
  EXPECT_FALSE(IsJoinerOutputShapeValid({2, 4}, 2, 4096));
  // The reverse mismatch is invalid as well.
  EXPECT_FALSE(IsJoinerOutputShapeValid({2, 4096}, 2, 4));
  // Right width, wrong number of rows.
  EXPECT_FALSE(IsJoinerOutputShapeValid({2, 4}, 3, 4));
  // Degenerate shapes and vocab sizes.
  EXPECT_FALSE(IsJoinerOutputShapeValid({}, 2, 4));
  EXPECT_FALSE(IsJoinerOutputShapeValid({2, 4}, 2, 0));
  EXPECT_FALSE(IsJoinerOutputShapeValid({2, 4}, 2, -1));
  EXPECT_FALSE(IsJoinerOutputShapeValid({2, -1}, 2, 4));
  EXPECT_FALSE(IsJoinerOutputShapeValid({0, -1, 4}, 0, 4));
  // Zero frames but a non-empty output is inconsistent.
  EXPECT_FALSE(IsJoinerOutputShapeValid({1, 4}, 0, 4));
}

}  // namespace
}  // namespace sherpa_onnx
