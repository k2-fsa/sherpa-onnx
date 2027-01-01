// sherpa-onnx/csrc/symbol-table-test.cc

#include "sherpa-onnx/csrc/symbol-table.h"

#include <cstdint>
#include <cstdio>
#include <string>

#include "gtest/gtest.h"
#include "sherpa-onnx/csrc/bbpe.h"
#include "sherpa-onnx/csrc/file-utils.h"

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
      std::string(
          "▁ 0\n"
          "a 1\n"
          "Ɛ 2\n"),
      /*is_file*/ false);
  return table;
}

TEST(SymbolTable, LoadSymbolTable) {
  // A buffer is used when it is non-empty; the file path is then ignored.
  std::string missing = "/does/not/exist";
  std::string buf = "<eps> 0\nN 1\n";
  SymbolTable from_buf = LoadSymbolTable(missing, buf);
  EXPECT_EQ(from_buf.NumSymbols(), 2);
  EXPECT_EQ(from_buf["<eps>"], 0);
  EXPECT_EQ(from_buf["N"], 1);

  // Without a buffer, the path is read as a file.
  std::string filename = ::testing::TempDir() + "load-symbol-table-test.txt";
  {
    auto os = OpenOutputFile(filename);
    os << buf;
  }
  std::string empty;
  SymbolTable from_file = LoadSymbolTable(filename, empty);
  EXPECT_EQ(from_file.NumSymbols(), 2);
  EXPECT_EQ(from_file["<eps>"], 0);
  EXPECT_EQ(from_file["N"], 1);
  std::remove(filename.c_str());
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
