// sherpa-onnx/csrc/symbol-table-test.cc

#include "sherpa-onnx/csrc/symbol-table.h"

#include <cstdint>
#include <string>

#include "gtest/gtest.h"
#include "sherpa-onnx/csrc/bbpe.h"

namespace sherpa_onnx {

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

}  // namespace sherpa_onnx
