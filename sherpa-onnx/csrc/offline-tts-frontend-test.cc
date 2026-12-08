// sherpa-onnx/csrc/offline-tts-frontend-test.cc
//
// Copyright (c)  2026  linzch3
// Copyright (c)  2026  kaveen

#include "sherpa-onnx/csrc/offline-tts-frontend.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "gtest/gtest.h"

namespace sherpa_onnx {

// espeak-ng outputs "ç" in "ich" as "c" + U+0327 (combining cedilla)
static const std::vector<char32_t> kIch = {0x026a, U'c', 0x0327};

static std::unordered_map<char32_t, int32_t> MakeTokens() {
  // A tiny Kokoro-like token table
  return {{U'^', 1}, {U'$', 2}, {U' ', 3}, {U'.', 4},  {U',', 5},
          {U'w', 6}, {U'ɜ', 7}, {U'ɹ', 8}, {U'l', 9},  {U'd', 10},
          {U'ˈ', 11}};
}

static std::vector<char32_t> Repeat(const std::u32string &word, int32_t n) {
  std::u32string s;
  for (int32_t i = 0; i != n; ++i) {
    if (i) s += U' ';
    s += word;
  }
  s += U'.';
  return {s.begin(), s.end()};
}

static std::vector<int64_t> Flatten(
    const std::vector<std::vector<int64_t>> &chunks) {
  std::vector<int64_t> ans;
  for (const auto &c : chunks) ans.insert(ans.end(), c.begin(), c.end());
  return ans;
}

TEST(PiperPhonemesToIdsMatcha, LongInputIsSplitAtWordBoundary) {
  auto token2id = MakeTokens();
  // 100 x "wˈɜɹld", 7 code points per word with the space; same input as
  // https://github.com/k2-fsa/sherpa-onnx/issues/4178
  auto phonemes = Repeat(U"wˈɜɹld", 100);

  auto chunks = PiperPhonemesToIdsMatcha(token2id, phonemes, false);
  ASSERT_GT(chunks.size(), 1u);

  for (size_t i = 0; i + 1 < chunks.size(); ++i) {
    EXPECT_LE(chunks[i].size(), 402u) << "chunk " << i;
    // every chunk except the last one ends right after a space
    EXPECT_EQ(chunks[i].back(), token2id.at(U' ')) << "chunk " << i;
    // and the next one starts with the first phoneme of a word
    EXPECT_EQ(chunks[i + 1].front(), token2id.at(U'w')) << "chunk " << i + 1;
  }

  // nothing is lost or duplicated
  auto unsplit = PiperPhonemesToIdsMatcha(token2id, phonemes, false,
                                         /*debug=*/false,
                                         /*max_token_len=*/100000);
  ASSERT_EQ(unsplit.size(), 1u);
  EXPECT_EQ(Flatten(chunks), unsplit[0]);
}

TEST(PiperPhonemesToIdsMatcha, LongInputWithBosEos) {
  auto token2id = MakeTokens();
  auto phonemes = Repeat(U"wˈɜɹld", 100);

  auto chunks = PiperPhonemesToIdsMatcha(token2id, phonemes, true);
  ASSERT_GT(chunks.size(), 1u);

  std::vector<int64_t> inner;
  for (size_t i = 0; i != chunks.size(); ++i) {
    const auto &c = chunks[i];
    ASSERT_GE(c.size(), 3u);
    EXPECT_EQ(c.front(), token2id.at(U'^'));
    EXPECT_EQ(c.back(), token2id.at(U'$'));
    if (i + 1 < chunks.size()) {
      EXPECT_EQ(c[c.size() - 2], token2id.at(U' ')) << "chunk " << i;
    }
    inner.insert(inner.end(), c.begin() + 1, c.end() - 1);
  }

  std::vector<int64_t> expected;
  for (auto p : phonemes) expected.push_back(token2id.at(p));
  EXPECT_EQ(inner, expected);
}

TEST(PiperPhonemesToIdsMatcha, NoBoundaryFallsBackToHardCut) {
  auto token2id = MakeTokens();
  std::vector<char32_t> phonemes(1000, U'w');

  auto chunks = PiperPhonemesToIdsMatcha(token2id, phonemes, false);
  ASSERT_EQ(chunks.size(), 3u);
  EXPECT_EQ(chunks[0].size(), 402u);
  EXPECT_EQ(chunks[1].size(), 402u);
  EXPECT_EQ(chunks[2].size(), 196u);
}

TEST(PiperPhonemesToIdsMatcha, ShortInputIsNotSplit) {
  auto token2id = MakeTokens();
  auto phonemes = Repeat(U"wˈɜɹld", 3);

  auto chunks = PiperPhonemesToIdsMatcha(token2id, phonemes, false);
  ASSERT_EQ(chunks.size(), 1u);
  EXPECT_EQ(chunks[0].size(), phonemes.size());
}

#if GTEST_HAS_STREAM_REDIRECTION && !SHERPA_ONNX_ENABLE_WASM && \
    !defined(__OHOS__)
TEST(PiperPhonemesToIdsMatcha, UnknownInputIsSkippedQuietly) {
  const auto token2id = MakeTokens();
  const std::vector<char32_t> phonemes = {U'w', U'\u2753', U'd'};

  testing::internal::CaptureStderr();
  const auto chunks = PiperPhonemesToIdsMatcha(token2id, phonemes, false);
  const auto log = testing::internal::GetCapturedStderr();

  EXPECT_EQ(chunks, (std::vector<std::vector<int64_t>>{{6, 10}}));
  EXPECT_TRUE(log.empty()) << log;

  testing::internal::CaptureStderr();
  const auto debug_chunks =
      PiperPhonemesToIdsMatcha(token2id, phonemes, false, /*debug=*/true);
  const auto debug_log = testing::internal::GetCapturedStderr();

  EXPECT_EQ(debug_chunks, chunks);
  EXPECT_NE(debug_log.find("U+2753"), std::string::npos);
}
#endif

TEST(OfflineTtsFrontend, CombiningCedillaIsMerged) {
  std::unordered_map<char32_t, int32_t> token2id = {
      {0x026a, 1}, {U'c', 2}, {0x00e7, 3}};

  auto ids = PiperPhonemesToIdsMatcha(token2id, kIch, false);
  ASSERT_EQ(ids.size(), 1);
  EXPECT_EQ(ids[0], (std::vector<int64_t>{1, 3}));
}

TEST(OfflineTtsFrontend, CombiningCedillaIsKeptIfItIsAToken) {
  std::unordered_map<char32_t, int32_t> token2id = {
      {0x026a, 1}, {U'c', 2}, {0x00e7, 3}, {0x0327, 4}};

  auto ids = PiperPhonemesToIdsMatcha(token2id, kIch, false);
  ASSERT_EQ(ids.size(), 1);
  EXPECT_EQ(ids[0], (std::vector<int64_t>{1, 2, 4}));
}

TEST(OfflineTtsFrontend, NoChangeWithoutCedillaToken) {
  std::unordered_map<char32_t, int32_t> token2id = {{0x026a, 1}, {U'c', 2}};

  auto ids = PiperPhonemesToIdsMatcha(token2id, kIch, false);
  ASSERT_EQ(ids.size(), 1);
  EXPECT_EQ(ids[0], (std::vector<int64_t>{1, 2}));
}

TEST(SplitKokoroTokenIds, ShortAndExactLimitUnchanged) {
  std::vector<int64_t> exact = {0, 6, 7, 8, 9, 10, 0};
  auto chunks = SplitKokoroTokenIds(exact, /*max_inner_len=*/5, {3});
  ASSERT_EQ(chunks.size(), 1u);
  EXPECT_EQ(chunks[0], exact);

  EXPECT_TRUE(SplitKokoroTokenIds({}, 5, {3}).empty());
  EXPECT_TRUE(SplitKokoroTokenIds({0, 0}, 5, {3}).empty());
  EXPECT_TRUE(SplitKokoroTokenIds(exact, 0, {3}).empty());
}

TEST(SplitKokoroTokenIds, BoundaryOverLimitSplitsAtBreakToken) {
  // 510 inner tokens exceeds max_inner_len=509 (style_dim_[0] == 510).
  const int64_t kSpace = 3;
  std::vector<int64_t> ids;
  ids.push_back(0);
  for (int i = 0; i < 51; ++i) {
    for (int j = 0; j < 9; ++j) {
      ids.push_back(6 + (j % 4));
    }
    ids.push_back(kSpace);
  }
  ids.push_back(0);
  ASSERT_EQ(ids.size(), 512u);

  auto chunks = SplitKokoroTokenIds(ids, /*max_inner_len=*/509, {kSpace});
  ASSERT_EQ(chunks.size(), 2u);

  std::vector<int64_t> reassembled;
  for (const auto &c : chunks) {
    ASSERT_GE(c.size(), 3u);
    EXPECT_EQ(c.front(), 0);
    EXPECT_EQ(c.back(), 0);
    EXPECT_LE(c.size() - 2, 509u);
    reassembled.insert(reassembled.end(), c.begin() + 1, c.end() - 1);
  }
  EXPECT_EQ(chunks[0][chunks[0].size() - 2], kSpace);
  EXPECT_EQ(chunks[0].size() - 2, 500u);
  EXPECT_EQ(chunks[1].size() - 2, 10u);

  std::vector<int64_t> expected(ids.begin() + 1, ids.end() - 1);
  EXPECT_EQ(reassembled, expected);
}

TEST(SplitKokoroTokenIds, NoBreakTokenFallsBackToHardCut) {
  std::vector<int64_t> ids(1002, 6);
  ids.front() = 0;
  ids.back() = 0;

  auto chunks = SplitKokoroTokenIds(ids, /*max_inner_len=*/400, {3, 4});
  ASSERT_EQ(chunks.size(), 3u);
  EXPECT_EQ(chunks[0].size() - 2, 400u);
  EXPECT_EQ(chunks[1].size() - 2, 400u);
  EXPECT_EQ(chunks[2].size() - 2, 200u);
  for (const auto &c : chunks) {
    EXPECT_EQ(c.front(), 0);
    EXPECT_EQ(c.back(), 0);
  }
}

}  // namespace sherpa_onnx
