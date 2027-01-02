// sherpa-onnx/csrc/recognizer-result-json-test.cc
//
// Copyright (c)  2026  hulkbig

#include <cstdint>
#include <locale>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "sherpa-onnx/csrc/keyword-spotter.h"
#include "sherpa-onnx/csrc/offline-stream.h"
#include "sherpa-onnx/csrc/online-recognizer.h"

namespace sherpa_onnx {
namespace {

std::vector<std::string> GetJsonStrings() {
  std::vector<std::string> strings = {"", "plain text", "\"quoted\" \\ path /",
                                      "你好世界 🌍"};
  std::string all_controls;
  for (int32_t c = 0; c < 0x20; ++c) {
    strings.emplace_back(1, static_cast<char>(c));
    all_controls.push_back(static_cast<char>(c));
  }
  strings.push_back("before" + all_controls + "after");
  return strings;
}

class RecognizerResultJsonTest : public ::testing::TestWithParam<std::string> {
};

TEST_P(RecognizerResultJsonTest, KeywordAndTokens) {
  KeywordResult result;
  result.keyword = GetParam();
  result.tokens = {GetParam(), std::string(1, static_cast<char>(0xab))};
  result.timestamps = {0.25f, 0.5f};
  auto json = nlohmann::json::parse(result.AsJsonString(), nullptr, false);
  ASSERT_FALSE(json.is_discarded());
  EXPECT_EQ(json["keyword"].get<std::string>(), result.keyword);
  EXPECT_EQ(json["tokens"][0].get<std::string>(), GetParam());
  EXPECT_EQ(json["tokens"][1], "<0xAB>");
}

TEST_P(RecognizerResultJsonTest, OnlineText) {
  OnlineRecognizerResult result;
  result.text = GetParam();
  auto json = nlohmann::json::parse(result.AsJsonString(), nullptr, false);
  ASSERT_FALSE(json.is_discarded());
  EXPECT_EQ(json["text"].get<std::string>(), GetParam());
}

TEST_P(RecognizerResultJsonTest, OnlineTokens) {
  OnlineRecognizerResult result;
  result.tokens = {"first", GetParam(), "last"};
  auto json = nlohmann::json::parse(result.AsJsonString(), nullptr, false);
  ASSERT_FALSE(json.is_discarded());
  EXPECT_EQ(json["tokens"].get<std::vector<std::string>>(), result.tokens);
}

TEST_P(RecognizerResultJsonTest, OfflineTextAndMetadata) {
  OfflineRecognitionResult result;
  result.text = GetParam();
  result.lang = GetParam();
  result.emotion = GetParam();
  result.event = GetParam();
  auto json = nlohmann::json::parse(result.AsJsonString(), nullptr, false);
  ASSERT_FALSE(json.is_discarded());
  for (const auto *field : {"text", "lang", "emotion", "event"}) {
    EXPECT_EQ(json[field].get<std::string>(), GetParam()) << field;
  }
}

TEST_P(RecognizerResultJsonTest, OfflineTokens) {
  OfflineRecognitionResult result;
  result.tokens = {"first", GetParam(), "last"};
  auto json = nlohmann::json::parse(result.AsJsonString(), nullptr, false);
  ASSERT_FALSE(json.is_discarded());
  EXPECT_EQ(json["tokens"].get<std::vector<std::string>>(), result.tokens);
}

TEST_P(RecognizerResultJsonTest, OfflineSegmentTexts) {
  OfflineRecognitionResult result;
  result.segment_timestamps = {0.0f, 1.0f, 2.0f};
  result.segment_durations = {1.0f, 1.0f, 1.0f};
  result.segment_texts = {"first", GetParam(), "last"};
  auto json = nlohmann::json::parse(result.AsJsonString(), nullptr, false);
  ASSERT_FALSE(json.is_discarded());
  EXPECT_EQ(json["segment_texts"].get<std::vector<std::string>>(),
            result.segment_texts);
}

INSTANTIATE_TEST_SUITE_P(Strings, RecognizerResultJsonTest,
                         ::testing::ValuesIn(GetJsonStrings()));

TEST(RecognizerResultJson, OfflineByteTokens) {
  OfflineRecognitionResult result;
  std::vector<std::string> expected;
  constexpr char hex[] = "0123456789ABCDEF";
  for (int32_t c = 0x80; c <= 0xff; ++c) {
    result.tokens.emplace_back(1, static_cast<char>(c));
    std::string token = "<0x";
    token += hex[c >> 4];
    token += hex[c & 0xf];
    expected.push_back(token + ">");
  }
  result.tokens.emplace_back("你好 🌍");
  expected.push_back(result.tokens.back());
  auto json = nlohmann::json::parse(result.AsJsonString(), nullptr, false);
  ASSERT_FALSE(json.is_discarded());
  EXPECT_EQ(json["tokens"].get<std::vector<std::string>>(), expected);
}

// Byte-level BPE models (e.g., Whisper) can split one UTF-8 character
// across tokens, so a token may hold a valid prefix followed by an
// incomplete sequence. Here " 스페인" (Korean) is split as
// " 스" + 0xED | 0x8E 0x98 | "인".
std::vector<std::string> GetSplitUtf8Tokens() {
  return {" \xec\x8a\xa4\xed", "\x8e\x98", "\xec\x9d\xb8"};
}

std::vector<std::string> GetEscapedSplitUtf8Tokens() {
  return {" \xec\x8a\xa4<0xED>", "<0x8E><0x98>", "\xec\x9d\xb8"};
}

TEST(RecognizerResultJson, OfflineMultiByteTokensWithInvalidUtf8) {
  OfflineRecognitionResult result;
  result.tokens = GetSplitUtf8Tokens();
  auto json = nlohmann::json::parse(result.AsJsonString(), nullptr, false);
  ASSERT_FALSE(json.is_discarded());
  EXPECT_EQ(json["tokens"].get<std::vector<std::string>>(),
            GetEscapedSplitUtf8Tokens());
}

TEST(RecognizerResultJson, OnlineTokensWithInvalidUtf8) {
  OnlineRecognizerResult result;
  result.tokens = GetSplitUtf8Tokens();
  result.tokens.emplace_back(1, static_cast<char>(0xb8));
  auto json = nlohmann::json::parse(result.AsJsonString(), nullptr, false);
  ASSERT_FALSE(json.is_discarded());

  auto expected = GetEscapedSplitUtf8Tokens();
  expected.emplace_back("<0xB8>");
  EXPECT_EQ(json["tokens"].get<std::vector<std::string>>(), expected);
}

// Exercise localized numbers without requiring a particular installed locale.
class CommaDecimal : public std::numpunct<char> {
 protected:
  char do_decimal_point() const override { return ','; }
  char do_thousands_sep() const override { return '.'; }
  std::string do_grouping() const override { return "\3"; }
};

class ResultJsonLocaleTest : public ::testing::Test {
 protected:
  void SetUp() override {
    std::locale::global(std::locale(std::locale::classic(), new CommaDecimal));
  }

  void TearDown() override { std::locale::global(original_); }

  const std::locale original_;
};

TEST_F(ResultJsonLocaleTest, Online) {
  OnlineRecognizerResult result;
  result.segment = 1234;
  result.start_time = 1.25f;
  result.timestamps = {0.5f};
  result.words = {1234};
  auto json = nlohmann::json::parse(result.AsJsonString(), nullptr, false);
  ASSERT_FALSE(json.is_discarded());
  EXPECT_EQ(json["segment"], 1234);
  EXPECT_EQ(json["start_time"], 1.25);
  EXPECT_EQ(json["timestamps"], nlohmann::json::array({0.5}));
  EXPECT_EQ(json["words"], nlohmann::json::array({1234}));
}

TEST_F(ResultJsonLocaleTest, Offline) {
  OfflineRecognitionResult result;
  result.timestamps = {1.25f};
  auto json = nlohmann::json::parse(result.AsJsonString(), nullptr, false);
  ASSERT_FALSE(json.is_discarded());
  EXPECT_EQ(json["timestamps"], nlohmann::json::array({1.25}));
}

TEST_F(ResultJsonLocaleTest, Keyword) {
  KeywordResult result;
  result.start_time = 1.25f;
  auto json = nlohmann::json::parse(result.AsJsonString(), nullptr, false);
  ASSERT_FALSE(json.is_discarded());
  EXPECT_EQ(json["start_time"], 1.25);
}

TEST(RecognizerResultJson, EmptyResults) {
  auto online = nlohmann::json::parse(OnlineRecognizerResult{}.AsJsonString());
  EXPECT_EQ(online["text"], "");
  EXPECT_EQ(online["tokens"], nlohmann::json::array());
  EXPECT_EQ(online["timestamps"], nlohmann::json::array());
  EXPECT_EQ(online["segment"], 0);
  EXPECT_EQ(online["start_time"], 0);
  EXPECT_EQ(online["is_final"], false);
  EXPECT_EQ(online["is_eof"], false);

  auto offline =
      nlohmann::json::parse(OfflineRecognitionResult{}.AsJsonString());
  for (const auto *field : {"text", "lang", "emotion", "event"}) {
    EXPECT_EQ(offline[field], "") << field;
  }
  EXPECT_EQ(offline["tokens"], nlohmann::json::array());
  EXPECT_EQ(offline["timestamps"], nlohmann::json::array());
  EXPECT_FALSE(offline.contains("segment_texts"));
}

}  // namespace
}  // namespace sherpa_onnx
