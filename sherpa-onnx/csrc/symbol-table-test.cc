// sherpa-onnx/csrc/symbol-table-test.cc
//
// Copyright (c)  2026  sherpa-onnx contributors

#include "sherpa-onnx/csrc/symbol-table.h"

#include <cstdint>
#include <sstream>
#include <string>

#include "gtest/gtest.h"
#include "sherpa-onnx/csrc/bbpe.h"

namespace sherpa_onnx {

TEST(SymbolTable, ReadTokensWithPadding) {
  std::istringstream input("  <blk> 0\r\n"
                           "\t1 \f\v\r\n"
                           "  2 3\t\n"
                           "哈哈 4");

  const auto tokens = ReadTokens(input);

  EXPECT_EQ(tokens.size(), 4u);
  EXPECT_EQ(tokens.at("<blk>"), 0);
  EXPECT_EQ(tokens.at(" "), 1);
  EXPECT_EQ(tokens.at("2"), 3);
  EXPECT_EQ(tokens.at("哈哈"), 4);
}

// Map each byte of text to its byte-level BPE symbol, as a bbpe model emits.
static std::string ByteEncode(const std::string &text) {
  const auto &id2token = GetByteBpeTableId2Token();
  std::string ans;
  for (char c : text) {
    ans += id2token.at(static_cast<uint8_t>(c));
  }
  return ans;
}

// A tiny tokens.txt that SymbolTable recognizes as byte-level BPE.
static SymbolTable MakeByteBpeTable() {
  SymbolTable table(
      "▁ 0\n"
      "a 1\n"
      "Ɛ 2\n",
      /*is_file*/ false);
  return table;
}

TEST(SymbolTable, DecodeByteBpeAscii) {
  SymbolTable table = MakeByteBpeTable();
  ASSERT_TRUE(table.IsByteBpe());

  EXPECT_EQ(table.DecodeByteBpe("▁HELLO▁world"), "HELLO world");
}

TEST(SymbolTable, DecodeByteBpeKeepsEveryByteSymbol) {
  SymbolTable table = MakeByteBpeTable();
  ASSERT_TRUE(table.IsByteBpe());

  // Byte symbols such as Ɛ and ŋ are letters that SplitUtf8() keeps inside
  // words; each must still decode to its own byte.
  for (const std::string text : {"a退", "kamiyoŋ", "ŋexalul", "Ɓaleeɓe",
                                  "你好HELLO", "ñeneen", "öffnen"}) {
    EXPECT_EQ(table.DecodeByteBpe(ByteEncode(text)), text) << text;
  }

  EXPECT_EQ(table.DecodeByteBpe("▁" + ByteEncode("HELLO") + "▁" +
                                ByteEncode("kamiyoŋ")),
            "HELLO kamiyoŋ");
}

TEST(SymbolTable, DecodeByteBpeWordBoundaries) {
  SymbolTable table = MakeByteBpeTable();
  ASSERT_TRUE(table.IsByteBpe());

  // After a non-ASCII letter, a word boundary is a space
  EXPECT_EQ(table.DecodeByteBpe(ByteEncode("ŋ") + "▁" + ByteEncode("a")),
            "ŋ a");
  EXPECT_EQ(table.DecodeByteBpe("▁" + ByteEncode("kamiyoŋ") + "▁" +
                                ByteEncode("ak") + "▁" + ByteEncode("café") +
                                "▁" + ByteEncode("noir")),
            "kamiyoŋ ak café noir");

  // After a CJK character it is not, as each one is a word of its own
  EXPECT_EQ(table.DecodeByteBpe("▁" + ByteEncode("你") + "▁" +
                                ByteEncode("好") + "▁" + ByteEncode("HELLO")),
            "你好HELLO");
  EXPECT_EQ(table.DecodeByteBpe("▁" + ByteEncode("HELLO") + "▁" +
                                ByteEncode("你")),
            "HELLO 你");

  // No doubled space, and none at the start
  EXPECT_EQ(table.DecodeByteBpe("▁▁" + ByteEncode("a") + "▁▁" +
                                ByteEncode("a")),
            "a a");
}

}  // namespace sherpa_onnx
