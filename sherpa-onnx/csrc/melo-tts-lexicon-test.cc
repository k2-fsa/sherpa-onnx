// sherpa-onnx/csrc/melo-tts-lexicon-test.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/melo-tts-lexicon.h"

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

static MeloTtsLexicon MakeLexicon() {
  std::string tokens = WriteTempFile("melo-tts-lexicon-tokens.txt",
                                     "_ 0\n"
                                     "n 1\n"
                                     "i 2\n"
                                     "h 3\n"
                                     "ao 4\n"
                                     ", 7\n"
                                     ". 8\n"
                                     "! 9\n"
                                     "? 10\n");
  std::string lexicon = WriteTempFile("melo-tts-lexicon-lexicon.txt",
                                      "你 n i 3 3\n"
                                      "好 h ao 3 3\n"
                                      "母 n i 3 3\n"
                                      "恩 h ao 3 3\n");
  OfflineTtsVitsModelMetaData meta_data;
  meta_data.is_melo_tts = true;
  return MeloTtsLexicon(lexicon, tokens, meta_data, /*debug=*/false);
}

TEST(MeloTtsLexiconTest, ChinesePunctuationIsNormalizedAndSplits) {
  MeloTtsLexicon lexicon = MakeLexicon();
  auto ans = lexicon.ConvertTextToTokenIds("你：好；你、好。");

  ASSERT_EQ(ans.size(), 4u);
  EXPECT_EQ(ans[0].tokens, (std::vector<int64_t>{1, 2, 7}));
  EXPECT_EQ(ans[0].tones, (std::vector<int64_t>{3, 3, 0}));
  EXPECT_EQ(ans[1].tokens, (std::vector<int64_t>{3, 4, 7}));
  EXPECT_EQ(ans[1].tones, (std::vector<int64_t>{3, 3, 0}));
  EXPECT_EQ(ans[2].tokens, (std::vector<int64_t>{1, 2, 7}));
  EXPECT_EQ(ans[2].tones, (std::vector<int64_t>{3, 3, 0}));
  EXPECT_EQ(ans[3].tokens, (std::vector<int64_t>{3, 4, 8}));
  EXPECT_EQ(ans[3].tones, (std::vector<int64_t>{3, 3, 0}));
}

TEST(MeloTtsLexiconTest, FullWidthSentencePunctuationNormalized) {
  MeloTtsLexicon lexicon = MakeLexicon();
  auto ans = lexicon.ConvertTextToTokenIds("你好。你好？你好！");

  ASSERT_EQ(ans.size(), 3u);
  EXPECT_EQ(ans[0].tokens, (std::vector<int64_t>{1, 2, 3, 4, 8}));
  EXPECT_EQ(ans[0].tones, (std::vector<int64_t>{3, 3, 3, 3, 0}));
  EXPECT_EQ(ans[1].tokens, (std::vector<int64_t>{1, 2, 3, 4, 10}));
  EXPECT_EQ(ans[1].tones, (std::vector<int64_t>{3, 3, 3, 3, 0}));
  EXPECT_EQ(ans[2].tokens, (std::vector<int64_t>{1, 2, 3, 4, 9}));
  EXPECT_EQ(ans[2].tones, (std::vector<int64_t>{3, 3, 3, 3, 0}));
}

TEST(MeloTtsLexiconTest, AsciiPunctuationUnchanged) {
  MeloTtsLexicon lexicon = MakeLexicon();
  auto ans = lexicon.ConvertTextToTokenIds("你好,你好.你好?你好!");

  ASSERT_EQ(ans.size(), 4u);
  EXPECT_EQ(ans[0].tokens, (std::vector<int64_t>{1, 2, 3, 4, 7}));
  EXPECT_EQ(ans[1].tokens, (std::vector<int64_t>{1, 2, 3, 4, 8}));
  EXPECT_EQ(ans[2].tokens, (std::vector<int64_t>{1, 2, 3, 4, 10}));
  EXPECT_EQ(ans[3].tokens, (std::vector<int64_t>{1, 2, 3, 4, 9}));
}

}  // namespace sherpa_onnx
