// sherpa-onnx/csrc/offline-text-chunk-test.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-text-chunk.h"

#include <string>
#include <string_view>

#include "gtest/gtest.h"

namespace sherpa_onnx {
namespace {

TEST(OfflineTextChunk, RespectsUtf8AndFitPredicate) {
  const std::string text = "one two 三四 five";
  auto chunk = FindNextOfflineTextChunk(
      text, 0, text.size(),
      [](std::string_view candidate) { return candidate.size() <= 9; });

  ASSERT_GT(chunk.end, chunk.begin);
  EXPECT_EQ(text.substr(chunk.begin, chunk.end - chunk.begin), "one two ");

  auto unicode = FindNextOfflineTextChunk(
      text, chunk.end, 4,
      [](std::string_view candidate) { return candidate == "三"; });
  EXPECT_EQ(text.substr(unicode.begin, unicode.end - unicode.begin), "三");
}

TEST(OfflineTextChunk, ReportsNoFit) {
  const std::string text = "中文";
  auto chunk = FindNextOfflineTextChunk(text, 0, text.size(),
                                        [](std::string_view) { return false; });

  EXPECT_EQ(chunk.begin, 0U);
  EXPECT_EQ(chunk.end, 0U);
}

TEST(OfflineTextChunk, PreservesParagraphBoundary) {
  const std::string text = "first\nsecond";
  auto chunk = FindNextOfflineTextChunk(
      text, 0, text.size(),
      [](std::string_view candidate) { return candidate.size() <= 6; });

  EXPECT_EQ(text.substr(chunk.begin, chunk.end - chunk.begin), "first\n");
  EXPECT_TRUE(chunk.paragraph_end);
}

TEST(OfflineTextChunk, PreservesSentenceBoundaryAtCandidateEnd) {
  const std::string text = "one two three. next";
  auto chunk = FindNextOfflineTextChunk(
      text, 0, 14,
      [](std::string_view candidate) { return candidate.size() <= 14; });

  EXPECT_EQ(text.substr(chunk.begin, chunk.end - chunk.begin),
            "one two three.");
}

TEST(OfflineTextChunk, PrefersHindiUrduAndArabicSentenceEnds) {
  auto first_chunk = [](const std::string &text, size_t max_bytes) {
    auto chunk = FindNextOfflineTextChunk(
        text, 0, max_bytes, [](std::string_view) { return true; });
    return text.substr(chunk.begin, chunk.end - chunk.begin);
  };

  // 5 bytes short of the end, so that the second sentence does not fit.
  auto check = [&](const std::string &first, const std::string &second) {
    const std::string text = first + second;
    EXPECT_EQ(first_chunk(text, text.size() - 5), first);
  };

  check("आज मौसम अच्छा है।", " हम बाहर जाएंगे।");
  check("یہ کتاب ہے۔", " وہ قلم ہے۔");
  check("كيف حالك؟", " أنا بخير اليوم");

  // The period of an abbreviation does not win over a danda.
  check("डॉ. राव आए।", " वे कल जाएंगे।");
}

TEST(OfflineTextChunk, KeepsNumbersAbbreviationsAndDomainNamesWhole) {
  // The chunk ends at most max_bytes after the start of the text.
  auto check = [](const std::string &text, size_t max_bytes,
                  const std::string &expected) {
    auto chunk = FindNextOfflineTextChunk(
        text, 0, max_bytes, [](std::string_view) { return true; });
    EXPECT_EQ(text.substr(chunk.begin, chunk.end - chunk.begin), expected);
  };

  // An earlier sentence end is used instead.
  check("It rained. The river rose 3.14 meters in a day.", 40, "It rained.");
  check("It rained. Then Dr. Smith came home late.", 30, "It rained.");
  check("Did it rain? See example.com for the full report.", 40,
        "Did it rain?");
  check("今天下雨。水位上升了3.14米，明天还会下雨。",
        std::string("今天下雨。水位上升了3.14米").size(), "今天下雨。");

  // The number continues after the last byte we look at.
  check("It rained. The river rose 3.14 meters.", 28, "It rained.");

  // There is no sentence end, so the text is cut at a space.
  check("The river rose 3.14 meters in one single day", 30,
        "The river rose 3.14 meters in ");

  // A sentence may end with a number.
  check("It was 2024. The river rose.", 20, "It was 2024.");
}

}  // namespace
}  // namespace sherpa_onnx
