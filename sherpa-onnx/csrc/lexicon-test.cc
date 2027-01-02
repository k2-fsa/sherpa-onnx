// sherpa-onnx/csrc/lexicon-test.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/lexicon.h"

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "sherpa-onnx/csrc/file-utils.h"

namespace sherpa_onnx {

static std::string WriteTempFile(const std::string &name,
                                 const std::string &content) {
  std::string path = ::testing::TempDir() + name;
  std::ofstream os = OpenOutputFile(path);
  os << content;
  return path;
}

TEST(LexiconTest, ChineseTrailingAndConsecutivePunctuationNoEmptySentence) {
  std::string tokens = WriteTempFile("lexicon-zh-tokens.txt",
                                     "sil 1\n"
                                     "eos 2\n"
                                     "#0 3\n"
                                     "ni3 4\n"
                                     "hao3 5\n"
                                     "shi4 6\n"
                                     "jie4 7\n");
  std::string lexicon_file = WriteTempFile("lexicon-zh-lexicon.txt",
                                           "你 ni3\n"
                                           "\n"
                                           "   \n"
                                           "好 hao3\n"
                                           "世 shi4\n"
                                           "界 jie4\n");

  Lexicon lexicon(lexicon_file, tokens, "。 ！ ，", "chinese", /*debug=*/false);

  // Trailing sentence-ending punctuation should not emit an extra [sil, sil,
  // eos]
  auto ans = lexicon.ConvertTextToTokenIds("你好。");
  ASSERT_EQ(ans.size(), 1u);
  EXPECT_EQ(ans[0].tokens, (std::vector<int64_t>{1, 4, 5, 3, 2}));

  // Consecutive or leading sentence-ending punctuation should not emit empties
  auto multi = lexicon.ConvertTextToTokenIds("。你好。。世界");
  ASSERT_EQ(multi.size(), 2u);
  EXPECT_EQ(multi[0].tokens, (std::vector<int64_t>{1, 4, 5, 3, 2}));
  EXPECT_EQ(multi[1].tokens, (std::vector<int64_t>{1, 6, 7, 1, 2}));

  // Empty or OOV-only text should return empty instead of [sil, sil, eos]
  EXPECT_TRUE(lexicon.ConvertTextToTokenIds("").empty());
  EXPECT_TRUE(lexicon.ConvertTextToTokenIds("未知。").empty());
}

TEST(LexiconTest, ChineseSilWithoutEosDoesNotThrow) {
  std::string tokens = WriteTempFile("lexicon-zh-noeos-tokens.txt",
                                     "sil 1\n"
                                     "ni3 4\n");
  std::string lexicon_file =
      WriteTempFile("lexicon-zh-noeos-lexicon.txt", "你 ni3\n");

  Lexicon lexicon(lexicon_file, tokens, "。", "chinese", /*debug=*/false);
  auto ans = lexicon.ConvertTextToTokenIds("你。");
  ASSERT_EQ(ans.size(), 1u);
  EXPECT_EQ(ans[0].tokens, (std::vector<int64_t>{1, 4, 1}));
}

TEST(LexiconTest, NonChineseMissingPunctuationAndBlankDoNotThrow) {
  std::string tokens = WriteTempFile("lexicon-en-tokens.txt",
                                     "  0\n"
                                     "h 1\n"
                                     "i 2\n"
                                     ", 3\n");
  std::string lexicon_file = WriteTempFile("lexicon-en-lexicon.txt",
                                           "hi h i\n"
                                           "\n");

  // "!" is in punctuations but absent from tokens.txt; must not throw.
  Lexicon lexicon(lexicon_file, tokens, ", . !", "english", /*debug=*/false);

  auto excl = lexicon.ConvertTextToTokenIds("hi!");
  ASSERT_EQ(excl.size(), 1u);
  EXPECT_EQ(excl[0].tokens, (std::vector<int64_t>{1, 2, 0, 0}));

  // Trailing comma must be preserved instead of being popped as a trailing
  // blank.
  auto comma = lexicon.ConvertTextToTokenIds("hi,");
  ASSERT_EQ(comma.size(), 1u);
  EXPECT_EQ(comma[0].tokens, (std::vector<int64_t>{1, 2, 0, 3}));

  // Leading/consecutive sentence breaks or OOV-only must not emit empty [blank]
  EXPECT_TRUE(lexicon.ConvertTextToTokenIds("..").empty());
  EXPECT_TRUE(lexicon.ConvertTextToTokenIds("unknown.").empty());
}

TEST(LexiconTest, NonChineseWithoutBlankTokenDoesNotThrow) {
  std::string tokens = WriteTempFile("lexicon-noblank-tokens.txt",
                                     "h 1\n"
                                     "i 2\n"
                                     ". 3\n");
  std::string lexicon_file =
      WriteTempFile("lexicon-noblank-lexicon.txt", "hi h i\n");

  Lexicon lexicon(lexicon_file, tokens, ".", "english", /*debug=*/false);
  auto ans = lexicon.ConvertTextToTokenIds("hi.");
  ASSERT_EQ(ans.size(), 1u);
  EXPECT_EQ(ans[0].tokens, (std::vector<int64_t>{1, 2, 3}));
}

}  // namespace sherpa_onnx
