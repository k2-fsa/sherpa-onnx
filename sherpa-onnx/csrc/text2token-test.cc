// sherpa-onnx/csrc/text2token-test.cc
//
// Copyright (c)  2024  Xiaomi Corporation

#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/utils.h"
#include "ssentencepiece/csrc/ssentencepiece.h"

namespace sherpa_onnx {

// Please refer to
// https://github.com/pkufool/sherpa-test-data
// to download test data for testing
static const char dir[] = "/tmp/sherpa-test-data";

TEST(TEXT2TOKEN, TEST_cjkchar) {
  std::ostringstream oss;
  oss << dir << "/text2token/tokens_cn.txt";

  std::string tokens = oss.str();

  if (!FileExists(tokens)) {
    SHERPA_ONNX_LOGE(
        "No test data found, skipping TEST_cjkchar()."
        "You can download the test data by: "
        "git clone https://github.com/pkufool/sherpa-test-data.git "
        "/tmp/sherpa-test-data");
    return;
  }

  auto sym_table = SymbolTable(tokens);

  std::string text =
      "世界人民大团结\n中国 V S 美国\n\n";  // Test blank lines also

  std::istringstream iss(text);

  std::vector<std::vector<int32_t>> ids;
  std::vector<float> scores;

  auto r = EncodeHotwords(iss, "cjkchar", sym_table, nullptr, &ids, &scores);

  std::vector<std::vector<int32_t>> expected_ids(
      {{379, 380, 72, 874, 93, 1251, 489}, {262, 147, 3423, 2476, 21, 147}});
  EXPECT_EQ(ids, expected_ids);

  EXPECT_EQ(scores.size(), 0);
}

TEST(TEXT2TOKEN, TEST_bpe) {
  std::ostringstream oss;
  oss << dir << "/text2token/tokens_en.txt";
  std::string tokens = oss.str();
  oss.clear();
  oss.str("");
  oss << dir << "/text2token/bpe_en.vocab";
  std::string bpe = oss.str();
  if (!FileExists(tokens) || !FileExists(bpe)) {
    SHERPA_ONNX_LOGE(
        "No test data found, skipping TEST_bpe()."
        "You can download the test data by: "
        "git clone https://github.com/pkufool/sherpa-test-data.git "
        "/tmp/sherpa-test-data");
    return;
  }

  auto sym_table = SymbolTable(tokens);
  auto bpe_processor = std::make_unique<ssentencepiece::Ssentencepiece>(bpe);

  std::string text = "HELLO WORLD\nI LOVE YOU :2.0";

  std::istringstream iss(text);

  std::vector<std::vector<int32_t>> ids;
  std::vector<float> scores;

  auto r =
      EncodeHotwords(iss, "bpe", sym_table, bpe_processor.get(), &ids, &scores);

  std::vector<std::vector<int32_t>> expected_ids(
      {{22, 58, 24, 425}, {19, 370, 47}});
  EXPECT_EQ(ids, expected_ids);

  std::vector<float> expected_scores({0, 2.0});
  EXPECT_EQ(scores, expected_scores);
}

TEST(TEXT2TOKEN, TEST_bpe_unknown_hotword_is_all_or_nothing) {
  std::string vocab = "<unk> 0\n▁ -1\n▁known 0\n";
  std::istringstream vocab_is(vocab);
  auto bpe_processor =
      std::make_unique<ssentencepiece::Ssentencepiece>(vocab_is);

  std::string tokens = "<unk> 0\n▁ 1\n▁known 2\n";
  auto sym_table = SymbolTable(tokens, false);

  std::istringstream known_iss("known");
  std::vector<std::vector<int32_t>> known_ids;
  std::vector<float> known_scores;
  EXPECT_TRUE(EncodeHotwords(known_iss, "bpe", sym_table, bpe_processor.get(),
                             &known_ids, &known_scores));
  EXPECT_EQ(known_ids, std::vector<std::vector<int32_t>>({{2}}));

  std::istringstream iss("known\nunknown");

  std::vector<std::vector<int32_t>> ids = {{99}};
  std::vector<float> scores = {99};
  EXPECT_FALSE(EncodeHotwords(iss, "bpe", sym_table, bpe_processor.get(),
                             &ids, &scores));
  EXPECT_TRUE(ids.empty());
  EXPECT_TRUE(scores.empty());
}

TEST(TEXT2TOKEN, TEST_bpe_merges) {
  // IDs are in merge order, as in tokens.txt of NeMo models
  std::string tokens =
      "<unk> 0\nbc 1\nab 2\n▁ab 3\nc 4\n▁ 5\na 6\nb 7\n<blk> 8\n";
  auto sym_table = SymbolTable(tokens, false);
  EXPECT_TRUE(sym_table.IsBpe());

  std::istringstream vocab_is(
      "<unk> 0\nbc 0\nab -1\n▁ab -2\nc -3\n▁ -4\na -5\nb -6\n");
  auto bpe_processor =
      std::make_unique<ssentencepiece::Ssentencepiece>(vocab_is);

  // bc is merged before ab, so abc is "▁ a bc". The split with the highest
  // score is "▁ab c".
  std::istringstream iss("abc ab :2.0");
  std::vector<std::vector<int32_t>> ids;
  std::vector<float> scores;
  EXPECT_TRUE(EncodeHotwords(iss, "bpe", sym_table, bpe_processor.get(), &ids,
                             &scores));
  EXPECT_EQ(ids, std::vector<std::vector<int32_t>>({{5, 6, 1, 3}}));
  EXPECT_EQ(scores, std::vector<float>({2.0}));
}

TEST(TEXT2TOKEN, TEST_bpe_unigram_vocab) {
  // ▁ab is not a merge of tokens with smaller IDs
  std::string tokens = "<unk> 0\n▁ab 1\nbc 2\nc 3\n▁ 4\na 5\nb 6\n";
  auto sym_table = SymbolTable(tokens, false);
  EXPECT_FALSE(sym_table.IsBpe());

  std::istringstream vocab_is(
      "<unk> 0\n▁ab -1\nbc -2\nc -3\n▁ -4\na -5\nb -6\n");
  auto bpe_processor =
      std::make_unique<ssentencepiece::Ssentencepiece>(vocab_is);

  std::istringstream iss("abc");
  std::vector<std::vector<int32_t>> ids;
  std::vector<float> scores;
  EXPECT_TRUE(EncodeHotwords(iss, "bpe", sym_table, bpe_processor.get(), &ids,
                             &scores));
  EXPECT_EQ(ids, std::vector<std::vector<int32_t>>({{1, 3}}));
}

TEST(TEXT2TOKEN, TEST_bpe_unigram_vocab_two_characters) {
  // Tokens with two characters do not tell BPE from unigram
  std::string tokens = "<unk> 0\n▁a 1\nab 2\n▁ 3\na 4\nb 5\n";
  auto sym_table = SymbolTable(tokens, false);
  EXPECT_FALSE(sym_table.IsBpe());

  std::istringstream vocab_is("<unk> 0\n▁a -1\nab -2\n▁ -3\na -4\nb -5\n");
  auto bpe_processor =
      std::make_unique<ssentencepiece::Ssentencepiece>(vocab_is);

  std::istringstream iss("ab");
  std::vector<std::vector<int32_t>> ids;
  std::vector<float> scores;
  EXPECT_TRUE(EncodeHotwords(iss, "bpe", sym_table, bpe_processor.get(), &ids,
                             &scores));
  EXPECT_EQ(ids, std::vector<std::vector<int32_t>>({{3, 2}}));
}

TEST(TEXT2TOKEN, TEST_cjkchar_oov_hotword_is_all_or_nothing) {
  // 旗 is not in tokens.txt
  std::string tokens = "<blk> 0\n山 1\n校 2\n区 3\n";
  auto sym_table = SymbolTable(tokens, false);

  std::istringstream iss("旗山\n旗山校区 :2.0");

  std::vector<std::vector<int32_t>> ids = {{99}};
  std::vector<float> scores = {99};
  EXPECT_FALSE(EncodeHotwords(iss, "cjkchar", sym_table, nullptr, &ids,
                              &scores));

  // Without the fix, ids is {{1}, {1, 2, 3}}, i.e., 山 and 山校区 would be
  // boosted instead.
  EXPECT_TRUE(ids.empty());
  EXPECT_TRUE(scores.empty());
}

TEST(TEXT2TOKEN, RejectsMalformedBoosts) {
  SymbolTable sym("<blk> 0\nA 1\nB 2\n", false);
  for (const char *boost : {":", ":bad", ":1.2oops", ":inf", ":nan"}) {
    SCOPED_TRACE(boost);
    std::istringstream is(std::string("A :1.5\nB ") + boost);
    std::vector<std::vector<int32_t>> ids = {{99}};
    std::vector<float> scores = {99};
    EXPECT_FALSE(EncodeHotwords(is, "cjkchar", sym, nullptr, &ids, &scores));
    EXPECT_TRUE(ids.empty());
    EXPECT_TRUE(scores.empty());
  }
}

TEST(TEXT2TOKEN, KeywordRulesWithoutLabelOutput) {
  SymbolTable sym("<blk> 0\n<unk> 1\nA 2\n", false);
  std::vector<std::vector<int32_t>> ids;
  std::vector<float> scores;
  std::vector<float> thresholds;
  std::istringstream valid("A :1.5 #0.25 @label");
  ASSERT_TRUE(
      EncodeKeywords(valid, sym, &ids, nullptr, &scores, &thresholds));
  EXPECT_EQ(ids, std::vector<std::vector<int32_t>>({{2}}));
  EXPECT_EQ(scores, std::vector<float>({1.5f}));
  EXPECT_EQ(thresholds, std::vector<float>({0.25f}));

  for (const char *bad : {"<blk>", "<unk>", "@only", "A #1.1", "A #0.2bad"}) {
    SCOPED_TRACE(bad);
    std::istringstream is(std::string("A @first\n") + bad);
    EXPECT_FALSE(EncodeKeywords(is, sym, &ids, nullptr, &scores, &thresholds));
    EXPECT_TRUE(ids.empty());
    EXPECT_TRUE(scores.empty());
    EXPECT_TRUE(thresholds.empty());
  }
}

TEST(TEXT2TOKEN, TEST_oov_keyword_is_all_or_nothing) {
  std::string tokens = "<blk> 0\n▁HE 1\nLL 2\nO 3\n";
  auto sym_table = SymbolTable(tokens, false);

  std::istringstream iss("▁HE LL O :1.5 #0.3 @HELLO\n▁HE LL ▁WORLD @HELLWORLD");

  std::vector<std::vector<int32_t>> ids;
  std::vector<std::string> keywords;
  std::vector<float> scores;
  std::vector<float> thresholds;
  EXPECT_FALSE(
      EncodeKeywords(iss, sym_table, &ids, &keywords, &scores, &thresholds));

  EXPECT_TRUE(ids.empty());
  EXPECT_TRUE(keywords.empty());
  EXPECT_TRUE(scores.empty());
  EXPECT_TRUE(thresholds.empty());
}

TEST(TEXT2TOKEN, TEST_cjkchar_bpe) {
  std::ostringstream oss;
  oss << dir << "/text2token/tokens_mix.txt";
  std::string tokens = oss.str();
  oss.clear();
  oss.str("");
  oss << dir << "/text2token/bpe_mix.vocab";
  std::string bpe = oss.str();
  if (!FileExists(tokens) || !FileExists(bpe)) {
    SHERPA_ONNX_LOGE(
        "No test data found, skipping TEST_cjkchar_bpe()."
        "You can download the test data by: "
        "git clone https://github.com/pkufool/sherpa-test-data.git "
        "/tmp/sherpa-test-data");
    return;
  }

  auto sym_table = SymbolTable(tokens);
  auto bpe_processor = std::make_unique<ssentencepiece::Ssentencepiece>(bpe);

  std::string text = "世界人民 GOES TOGETHER :1.5\n中国 GOES WITH 美国 :0.5";

  std::istringstream iss(text);

  std::vector<std::vector<int32_t>> ids;
  std::vector<float> scores;

  auto r = EncodeHotwords(iss, "cjkchar+bpe", sym_table, bpe_processor.get(),
                          &ids, &scores);

  std::vector<std::vector<int32_t>> expected_ids(
      {{1368, 1392, 557, 680, 275, 178, 475},
       {685, 736, 275, 178, 179, 921, 736}});
  EXPECT_EQ(ids, expected_ids);

  std::vector<float> expected_scores({1.5, 0.5});
  EXPECT_EQ(scores, expected_scores);
}

TEST(TEXT2TOKEN, TEST_bbpe) {
  std::ostringstream oss;
  oss << dir << "/text2token/tokens_bbpe.txt";
  std::string tokens = oss.str();
  oss.clear();
  oss.str("");
  oss << dir << "/text2token/bbpe.vocab";
  std::string bpe = oss.str();
  if (!FileExists(tokens) || !FileExists(bpe)) {
    SHERPA_ONNX_LOGE(
        "No test data found, skipping TEST_bbpe()."
        "You can download the test data by: "
        "git clone https://github.com/pkufool/sherpa-test-data.git "
        "/tmp/sherpa-test-data");
    return;
  }

  auto sym_table = SymbolTable(tokens);
  auto bpe_processor = std::make_unique<ssentencepiece::Ssentencepiece>(bpe);

  std::string text = "频繁 :1.0\n李鞑靼";

  std::istringstream iss(text);

  std::vector<std::vector<int32_t>> ids;
  std::vector<float> scores;

  auto r =
      EncodeHotwords(iss, "bpe", sym_table, bpe_processor.get(), &ids, &scores);

  std::vector<std::vector<int32_t>> expected_ids(
      {{259, 1118, 234, 188, 132}, {259, 1585, 236, 161, 148, 236, 160, 191}});
  EXPECT_EQ(ids, expected_ids);

  std::vector<float> expected_scores({1.0, 0});
  EXPECT_EQ(scores, expected_scores);
}

TEST(TEXT2TOKEN, TEST_bbpe_non_cjk) {
  // bbpe models are trained on byte_encode(tokenize_by_CJK_char(text)) in
  // icefall, so "你好HELLO" is seen as "你 好 HELLO": one word per CJK
  // character, while "HELLO" stays one word. A tiny vocabulary in the
  // byte-mapped form is enough to check this. After mapping each byte,
  // 你 is "ƋţŅ" and 好 is "ƌŋţ".
  std::string vocab =
      "<unk> 0\n"
      "▁ -10\n"
      "H -10\n"
      "E -10\n"
      "L -10\n"
      "O -10\n"
      "▁HELLO -1\n"
      "▁ƋţŅ -1\n"
      "▁ƌŋţ -1\n";
  std::istringstream vocab_is(vocab);
  auto bpe_processor =
      std::make_unique<ssentencepiece::Ssentencepiece>(vocab_is);

  std::string tokens =
      "<unk> 0\n"
      "▁ 1\n"
      "H 2\n"
      "E 3\n"
      "L 4\n"
      "O 5\n"
      "▁HELLO 6\n"
      "▁ƋţŅ 7\n"
      "▁ƌŋţ 8\n";
  auto sym_table = SymbolTable(tokens, false);

  std::string text = "HELLO :2.0\n你好HELLO\n你好";
  std::istringstream iss(text);

  std::vector<std::vector<int32_t>> ids;
  std::vector<float> scores;

  auto r = EncodeHotwords(iss, "bbpe", sym_table, bpe_processor.get(), &ids,
                          &scores);
  EXPECT_TRUE(r);

  std::vector<std::vector<int32_t>> expected_ids({{6}, {7, 8, 6}, {7, 8}});
  EXPECT_EQ(ids, expected_ids);

  std::vector<float> expected_scores({2.0, 0, 0});
  EXPECT_EQ(scores, expected_scores);
}

// A ':' or '#' token whose remainder is not a number used to reach std::stof,
// which throws std::invalid_argument or std::out_of_range. The exception left
// EncodeHotwords, and through the C API it reached a C caller, which cannot
// catch it, so the process aborted. Such a line is now reported like any other
// line that cannot be encoded.
// See https://github.com/k2-fsa/sherpa-onnx/issues/4528
TEST(TEXT2TOKEN, TEST_hotword_non_numeric_score_is_all_or_nothing) {
  std::string tokens = "<unk> 0\n▁ 1\na 2\n";
  auto sym_table = SymbolTable(tokens, false);

  std::istringstream iss("a :x");
  std::vector<std::vector<int32_t>> ids = {{99}};
  std::vector<float> scores = {99};

  EXPECT_FALSE(
      EncodeHotwords(iss, "cjkchar", sym_table, nullptr, &ids, &scores));
  EXPECT_TRUE(ids.empty());
  EXPECT_TRUE(scores.empty());
}

TEST(TEXT2TOKEN, TEST_hotword_bare_threshold_is_all_or_nothing) {
  std::string tokens = "<unk> 0\n▁ 1\na 2\n";
  auto sym_table = SymbolTable(tokens, false);

  std::istringstream iss("#");
  std::vector<std::vector<int32_t>> ids = {{99}};
  std::vector<float> scores = {99};

  EXPECT_FALSE(
      EncodeHotwords(iss, "cjkchar", sym_table, nullptr, &ids, &scores));
  EXPECT_TRUE(ids.empty());
  EXPECT_TRUE(scores.empty());
}

TEST(TEXT2TOKEN, TEST_hotword_out_of_range_score_is_all_or_nothing) {
  std::string tokens = "<unk> 0\n▁ 1\na 2\n";
  auto sym_table = SymbolTable(tokens, false);

  std::istringstream iss("a :1e999");
  std::vector<std::vector<int32_t>> ids = {{99}};
  std::vector<float> scores = {99};

  EXPECT_FALSE(
      EncodeHotwords(iss, "cjkchar", sym_table, nullptr, &ids, &scores));
  EXPECT_TRUE(ids.empty());
  EXPECT_TRUE(scores.empty());
}

TEST(TEXT2TOKEN, TEST_hotword_valid_score_is_unchanged) {
  std::string tokens = "<unk> 0\n▁ 1\na 2\n";
  auto sym_table = SymbolTable(tokens, false);

  std::istringstream iss("a :1.5");
  std::vector<std::vector<int32_t>> ids;
  std::vector<float> scores;

  EXPECT_TRUE(
      EncodeHotwords(iss, "cjkchar", sym_table, nullptr, &ids, &scores));
  EXPECT_EQ(ids, std::vector<std::vector<int32_t>>({{2}}));
  EXPECT_EQ(scores, std::vector<float>({1.5}));
}

}  // namespace sherpa_onnx
