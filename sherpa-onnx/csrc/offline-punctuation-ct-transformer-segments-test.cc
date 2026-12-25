// sherpa-onnx/csrc/offline-punctuation-ct-transformer-segments-test.cc
//
// Copyright (c)  2024  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-punctuation-ct-transformer-segments.h"

#include <cstdint>
#include <vector>

#include "gtest/gtest.h"

namespace sherpa_onnx {

namespace {

constexpr int32_t kUnderline = 0;
constexpr int32_t kComma = 1;
constexpr int32_t kDot = 2;
constexpr int32_t kQuest = 3;

// A fake model: tokens listed in `sentence_ends` get a dot, all other tokens
// get no punctuation, regardless of the window they are in.
std::vector<int32_t> Collect(int32_t num_tokens,
                             const std::vector<int32_t> &sentence_ends) {
  auto predict = [&](int32_t start, int32_t end) {
    std::vector<int32_t> ans(end - start, kUnderline);
    for (int32_t e : sentence_ends) {
      if (e >= start && e < end) {
        ans[e - start] = kDot;
      }
    }
    return ans;
  };
  return CollectCtTransformerPunctuations(num_tokens, kDot, kQuest, kComma,
                                          predict);
}

}  // namespace

TEST(CtTransformerSegments, NoTokenIsDropped) {
  for (int32_t n = 1; n <= 120; ++n) {
    auto ans = Collect(n, {});
    EXPECT_EQ(static_cast<int32_t>(ans.size()), n) << "n = " << n;
  }
}

// The last window contains a sentence end followed by more tokens. Those
// trailing tokens used to be dropped.
TEST(CtTransformerSegments, TokensAfterLastSentenceEndAreKept) {
  // 98 tokens. The window [0, 98) ends a sentence at token 81, so the next
  // window starts at 82. The model then ends another sentence at the third
  // token of that window, followed by 12 more tokens.
  auto predict = [](int32_t start, int32_t end) {
    std::vector<int32_t> ans(end - start, kUnderline);
    if (start == 0 && end > 81) {
      ans[81] = kDot;
    } else if (start == 82) {
      ans[2] = kDot;
    }
    return ans;
  };
  auto ans =
      CollectCtTransformerPunctuations(98, kDot, kQuest, kComma, predict);
  ASSERT_EQ(ans.size(), 98u);
  EXPECT_EQ(ans[81], kDot);
  EXPECT_EQ(ans[84], kDot);
}

TEST(CtTransformerSegments, SentenceEndsAreKept) {
  auto ans = Collect(60, {10, 35});
  ASSERT_EQ(ans.size(), 60u);
  EXPECT_EQ(ans[10], kDot);
  EXPECT_EQ(ans[35], kDot);
}

TEST(CtTransformerSegments, LongInputWithoutPunctuation) {
  auto ans = Collect(498, {});
  EXPECT_EQ(ans.size(), 498u);
}

}  // namespace sherpa_onnx
