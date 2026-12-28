// sherpa-onnx/csrc/online-recognizer-transducer-impl-test.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/online-recognizer-transducer-impl.h"

#include <cstdint>
#include <string>
#include <vector>

#include "gtest/gtest.h"

namespace sherpa_onnx {
namespace {

// A line containing only an ID defines the space token with that ID.
const char *kSymbols = R"(<blk> 0
<unk> 1
你 2
好 3
4
그 5
는 6
괜 7
)";

std::string Decode(const std::vector<int64_t> &tokens,
                   bool remove_cjk_space) {
  SymbolTable symbols(kSymbols, false);
  OnlineTransducerDecoderResult decoded;
  decoded.tokens = tokens;
  return Convert(decoded, symbols, 10, 4, 0, 0, remove_cjk_space).text;
}

TEST(OnlineTransducerConvert, SkipUnknownTokenAndItsTimestampAndScores) {
  SymbolTable symbols(kSymbols, false);
  OnlineTransducerDecoderResult decoded;
  decoded.tokens = {1, 2, 1, 3};  // <unk> 你 <unk> 好
  decoded.timestamps = {1, 3, 5, 9};
  decoded.ys_probs = {-1, -2, -3, -4};
  decoded.lm_probs = {-5, -6, -7, -8};
  decoded.context_scores = {0, 1, 2, 3};

  auto r = Convert(decoded, symbols, 10, 4, 0, 0);
  EXPECT_EQ(r.text, "你好");
  EXPECT_EQ(r.tokens, (std::vector<std::string>{"你", "好"}));
  EXPECT_EQ(r.ys_probs, (std::vector<float>{-2, -4}));
  EXPECT_EQ(r.lm_probs, (std::vector<float>{-6, -8}));
  EXPECT_EQ(r.context_scores, (std::vector<float>{1, 3}));
  ASSERT_EQ(r.timestamps.size(), 2);
  EXPECT_FLOAT_EQ(r.timestamps[0], 0.12f);
  EXPECT_FLOAT_EQ(r.timestamps[1], 0.36f);
}

TEST(OnlineTransducerConvert, OnlyUnknownTokens) {
  SymbolTable symbols(kSymbols, false);
  OnlineTransducerDecoderResult decoded;
  decoded.tokens = {1, 1};
  decoded.timestamps = {0, 1};
  decoded.ys_probs = {-1, -2};

  auto r = Convert(decoded, symbols, 10, 4, 0, 0);
  EXPECT_TRUE(r.text.empty());
  EXPECT_TRUE(r.tokens.empty());
  EXPECT_TRUE(r.timestamps.empty());
  EXPECT_TRUE(r.ys_probs.empty());
}

TEST(OnlineTransducerConvert, RemoveCjkSpaceEnabled) {
  // "你 好" -> "你好"
  EXPECT_EQ(Decode({2, 4, 3}, true), "你好");
  // Korean keeps its word spaces: "그는 괜" is left untouched
  EXPECT_EQ(Decode({5, 6, 4, 7}, true), "그는 괜");
}

TEST(OnlineTransducerConvert, RemoveCjkSpaceDisabled) {
  // "你 好" keeps its space
  EXPECT_EQ(Decode({2, 4, 3}, false), "你 好");
  EXPECT_EQ(Decode({5, 6, 4, 7}, false), "그는 괜");
}

TEST(OnlineTransducerConvert, RemoveCjkSpaceDefaultsToEnabled) {
  SymbolTable symbols(kSymbols, false);
  OnlineTransducerDecoderResult decoded;
  decoded.tokens = {2, 4, 3};
  EXPECT_EQ(Convert(decoded, symbols, 10, 4, 0, 0).text, "你好");
}

}  // namespace
}  // namespace sherpa_onnx
