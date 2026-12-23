// sherpa-onnx/csrc/character-lexicon-test.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/character-lexicon.h"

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

static CharacterLexicon MakeLexicon(bool use_g2pw = false) {
  std::string tokens = WriteTempFile("character-lexicon-tokens.txt",
                                     "_ 0\n"
                                     "^ 1\n"
                                     "$ 2\n"
                                     "n 3\n"
                                     "i 4\n"
                                     "h 5\n"
                                     "ao 6\n"
                                     "， 7\n"
                                     "。 8\n"
                                     "！ 9\n"
                                     "？ 10\n");
  std::string lexicon = WriteTempFile("character-lexicon-lexicon.txt",
                                      "你 n i\n"
                                      "好 h ao\n");
  return CharacterLexicon(lexicon, tokens, /*debug=*/false, use_g2pw);
}

TEST(CharacterLexiconTest, ChinesePunctuationIsNormalizedAndSplits) {
  CharacterLexicon lexicon = MakeLexicon();
  auto ans = lexicon.ConvertTextToTokenIds("你：好；你、好.");

  ASSERT_EQ(ans.size(), 4u);
  EXPECT_EQ(ans[0].tokens, (std::vector<int64_t>{3, 4, 7}));
  EXPECT_EQ(ans[1].tokens, (std::vector<int64_t>{5, 6, 7}));
  EXPECT_EQ(ans[2].tokens, (std::vector<int64_t>{3, 4, 7}));
  EXPECT_EQ(ans[3].tokens, (std::vector<int64_t>{5, 6, 8}));
}

TEST(CharacterLexiconTest, AsciiPunctuationNormalizedAndSplits) {
  CharacterLexicon lexicon = MakeLexicon();
  auto ans = lexicon.ConvertTextToTokenIds("你好.你好?你好!");

  ASSERT_EQ(ans.size(), 3u);
  EXPECT_EQ(ans[0].tokens, (std::vector<int64_t>{3, 4, 5, 6, 8}));
  EXPECT_EQ(ans[1].tokens, (std::vector<int64_t>{3, 4, 5, 6, 10}));
  EXPECT_EQ(ans[2].tokens, (std::vector<int64_t>{3, 4, 5, 6, 9}));
}

TEST(CharacterLexiconTest, ConsecutiveNormalizedPunctuationCollapsed) {
  CharacterLexicon lexicon = MakeLexicon();
  auto ans = lexicon.ConvertTextToTokenIds("你好：；你好");

  ASSERT_EQ(ans.size(), 2u);
  EXPECT_EQ(ans[0].tokens, (std::vector<int64_t>{3, 4, 5, 6, 7}));
  EXPECT_EQ(ans[1].tokens, (std::vector<int64_t>{3, 4, 5, 6}));
}

TEST(CharacterLexiconTest, G2pwBosEosWithNormalizedPunctuation) {
  CharacterLexicon lexicon = MakeLexicon(/*use_g2pw=*/true);
  auto ans = lexicon.ConvertTextToTokenIds("你：好");

  ASSERT_EQ(ans.size(), 2u);
  EXPECT_EQ(ans[0].tokens, (std::vector<int64_t>{1, 3, 4, 7, 2}));
  EXPECT_EQ(ans[1].tokens, (std::vector<int64_t>{1, 5, 6, 2}));
}

TEST(CharacterLexiconTest, G2pwTerminalPunctuationDoesNotEmitBosOnlySentence) {
  CharacterLexicon lexicon = MakeLexicon(/*use_g2pw=*/true);
  auto ans = lexicon.ConvertTextToTokenIds("你：");

  ASSERT_EQ(ans.size(), 1u);
  EXPECT_EQ(ans[0].tokens, (std::vector<int64_t>{1, 3, 4, 7, 2}));
}

}  // namespace sherpa_onnx
