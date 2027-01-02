// sherpa-onnx/csrc/homophone-replacer-test.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/homophone-replacer.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "fst/arcsort.h"
#include "fst/vector-fst.h"
#include "gtest/gtest.h"
#include "sherpa-onnx/csrc/file-utils.h"

namespace sherpa_onnx {
namespace {

using RulePair = std::pair<std::string, std::string>;

fst::StdVectorFst BuildRuleFst(const std::vector<RulePair> &rules) {
  using Arc = fst::StdArc;
  using Weight = Arc::Weight;

  fst::StdVectorFst fst;
  auto start = fst.AddState();
  fst.SetStart(start);
  fst.SetFinal(start, Weight::One());

  // Identity self-loop over all non-null bytes with positive cost so matching
  // replacement paths (cost 0) are preferred by ShortestPath.
  const Weight kIdentityCost(1.0f);
  for (int32_t b = 1; b < 256; ++b) {
    fst.AddArc(start, Arc(b, b, kIdentityCost, start));
  }

  for (const auto &rule : rules) {
    const std::string &in = rule.first;
    const std::string &out = rule.second;
    size_t steps = std::max(in.size(), out.size());
    if (steps == 0) {
      continue;
    }

    auto cur = start;
    for (size_t k = 0; k < steps; ++k) {
      int32_t ilabel = k < in.size() ? static_cast<uint8_t>(in[k]) : 0;
      int32_t olabel = k < out.size() ? static_cast<uint8_t>(out[k]) : 0;
      auto next = (k + 1 == steps) ? start : fst.AddState();
      fst.AddArc(cur, Arc(ilabel, olabel, Weight::One(), next));
      cur = next;
    }
  }

  fst::ArcSort(&fst, fst::ILabelCompare<Arc>());
  return fst;
}

class HomophoneReplacerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    std::string prefix =
        ::testing::TempDir() + "homophone-replacer-test-" +
        ::testing::UnitTest::GetInstance()->current_test_info()->name();
    lexicon_path_ = prefix + ".lexicon.txt";
    fst_path_ = prefix + ".replace.fst";

    {
      std::ofstream os = OpenOutputFile(lexicon_path_);
      os << "你 ni3\n"
         << "好 hao3\n"
         << "这 zhe4\n"
         << "是 shi4\n"
         << "测 ce4\n"
         << "试 shi4\n"
         << "我 wo3\n"
         << "流 liu2\n"
         << "得 de2\n"
         << "滑 hua2\n"
         << "去 qu4\n"
         << "银 yin2\n"
         << "行 xing2\n"
         << "走 zou3\n"
         << "银行 yin2 hang2\n"
         << "长 chang2\n"
         << "词 ci2\n"
         << "世 shi4\n"
         << "界 jie4\n"
         << "红 hong2\n"
         << "楼 lou2\n"
         << "梦 meng4\n"
         << "第 di4\n"
         << "一 yi1\n"
         << "二 er4\n"
         << "年 nian2\n"
         << "月 yue4\n"
         << "私 si1\n"
         << "買 mai3\n";
    }

    fst::StdVectorFst rule_fst = BuildRuleFst({
        {"ce4shi4", "策士"},
        {"liu2de2hua2", "刘德华"},
        {"yin2hang2", "银航"},
        {"chang2ci2", "较长替换词"},
    });
    ASSERT_TRUE(rule_fst.Write(fst_path_));

    HomophoneReplacerConfig config;
    config.lexicon = lexicon_path_;
    config.rule_fsts = fst_path_;
    replacer_ = std::make_unique<HomophoneReplacer>(config);
  }

  void TearDown() override {
    replacer_.reset();
    std::remove(lexicon_path_.c_str());
    std::remove(fst_path_.c_str());
  }

  std::string lexicon_path_;
  std::string fst_path_;
  std::unique_ptr<HomophoneReplacer> replacer_;
};

TEST_F(HomophoneReplacerTest, PreservesEnglishDigitAndPunctuationSpacing) {
  const std::string sentence =
      "The tribal chieftain called for the boy and presented him with 50 "
      "pieces of code.";
  EXPECT_EQ(replacer_->Apply(sentence), sentence);

  const std::string punctuated = "Hello, world! It's 3.14 (a-b).";
  EXPECT_EQ(replacer_->Apply(punctuated), punctuated);

  const std::string curly_quotes = "“Hello,” “world”";
  EXPECT_EQ(replacer_->Apply(curly_quotes), curly_quotes);

  const std::string whitespace = "  hello  world\tfoo\nbar  ";
  EXPECT_EQ(replacer_->Apply(whitespace), whitespace);
}

TEST_F(HomophoneReplacerTest, PreservesKoreanWordSpacing) {
  const std::string korean = "조금만 생각을 하면서 살면 훨씬 편할 거야.";
  EXPECT_EQ(replacer_->Apply(korean), korean);

  EXPECT_EQ(replacer_->Apply("漢字 한글"), "漢字 한글");
  EXPECT_EQ(replacer_->Apply("한글 漢字"), "한글 漢字");
}

TEST_F(HomophoneReplacerTest, PreservesJapaneseModelSpacing) {
  const std::string japanese =
      "こんにちは、私 は アイフォン 15プロ を 買い ま した。";
  EXPECT_EQ(replacer_->Apply(japanese), japanese);

  EXPECT_EQ(replacer_->Apply("こんにちは、 はい。"), "こんにちは、 はい。");
}

TEST_F(HomophoneReplacerTest, PreservesAccentedAndNonAsciiSpacing) {
  EXPECT_EQ(replacer_->Apply("über alles, café au lait"),
            "über alles, café au lait");
  EXPECT_EQ(replacer_->Apply("Привет мир!"), "Привет мир!");
  EXPECT_EQ(replacer_->Apply("مرحبا بالعالم"), "مرحبا بالعالم");
  EXPECT_EQ(replacer_->Apply("Ａ Ｂ"), "Ａ Ｂ");
  EXPECT_EQ(replacer_->Apply("Hello 😀 world!"), "Hello 😀 world!");
}

TEST_F(HomophoneReplacerTest, PreservesMixedChineseEnglishSpacing) {
  EXPECT_EQ(replacer_->Apply("hello你好"), "hello你好");
  EXPECT_EQ(replacer_->Apply("hello 你好"), "hello 你好");
  EXPECT_EQ(replacer_->Apply("你好 hello"), "你好 hello");
  EXPECT_EQ(replacer_->Apply("你好hello"), "你好hello");
  EXPECT_EQ(replacer_->Apply("2024 年 12 月"), "2024 年 12 月");
  EXPECT_EQ(replacer_->Apply("你好， hello"), "你好， hello");
}

TEST_F(HomophoneReplacerTest, ReplacesChineseHomophonesAndRemovesInnerSpaces) {
  EXPECT_EQ(replacer_->Apply("这是测试。"), "这是策士。");
  EXPECT_EQ(replacer_->Apply("我是流得滑。"), "我是刘德华。");

  // Spaces between Han characters or fullwidth punctuation are removed so
  // Chinese token-level spacing still matches phrases and FST rules.
  EXPECT_EQ(replacer_->Apply("你 好"), "你好");
  EXPECT_EQ(replacer_->Apply("测 试"), "策士");
  EXPECT_EQ(replacer_->Apply("我 是 流 得 滑 。"), "我是刘德华。");
  EXPECT_EQ(replacer_->Apply("你 好 ， 世 界 ！"), "你好，世界！");
  EXPECT_EQ(replacer_->Apply("《 红楼梦 》"), "《红楼梦》");
  EXPECT_EQ(replacer_->Apply("你好。 测试"), "你好。策士");
  EXPECT_EQ(replacer_->Apply("你  好"), "你好");
  EXPECT_EQ(replacer_->Apply("\xf0\xa0\x80\x80 \xf0\xa0\x80\x81"),
            "\xf0\xa0\x80\x80\xf0\xa0\x80\x81");

  // Non-space whitespace such as newlines and ideographic spaces is kept.
  EXPECT_EQ(replacer_->Apply("第一行\n第二行"), "第一行\n第二行");
  EXPECT_EQ(replacer_->Apply("你好\xe3\x80\x80世界"), "你好\xe3\x80\x80世界");

  // Polyphone phrase matching still works across removed Han spaces.
  EXPECT_EQ(replacer_->Apply("去 银 行"), "去银航");
  EXPECT_EQ(replacer_->Apply("去行走"), "去行走");
}

TEST_F(HomophoneReplacerTest, ReplacesChineseInsideMultilingualText) {
  EXPECT_EQ(replacer_->Apply("I saw 测试 and 50 pieces of code."),
            "I saw 策士 and 50 pieces of code.");
  EXPECT_EQ(replacer_->Apply("hello测试world."), "hello策士world.");
  EXPECT_EQ(replacer_->Apply("hello 测 试 world."), "hello 策士 world.");
  EXPECT_EQ(replacer_->Apply("조금만 测试 하면서."), "조금만 策士 하면서.");
  EXPECT_EQ(replacer_->Apply("see 长词 here."), "see 较长替换词 here.");
}

TEST_F(HomophoneReplacerTest, HandlesEmptyWhitespaceAndInvalidUtf8) {
  EXPECT_EQ(replacer_->Apply(""), "");
  EXPECT_EQ(replacer_->Apply("   "), "   ");
  EXPECT_EQ(replacer_->Apply(" 你好 "), " 你好 ");
  EXPECT_EQ(replacer_->Apply("你\xff好"), "你好");
  EXPECT_EQ(replacer_->Apply("hello \xc4 world"), "hello  world");
}

}  // namespace
}  // namespace sherpa_onnx
