// sherpa-onnx/csrc/offline-recognizer-paraformer-impl-test.cc
//
// Copyright (c)  2026  MarshalXu

#include "sherpa-onnx/csrc/offline-recognizer-paraformer-impl.h"
#include "sherpa-onnx/csrc/online-recognizer-paraformer-impl.h"

#include "gtest/gtest.h"

namespace sherpa_onnx {
namespace {

template <typename T>
class ParaformerConvertTest : public ::testing::Test {};

using DecoderResults = ::testing::Types<OfflineParaformerDecoderResult,
                                        OnlineParaformerDecoderResult>;
TYPED_TEST_SUITE(ParaformerConvertTest, DecoderResults);

TYPED_TEST(ParaformerConvertTest, PreservesStandaloneAtSign) {
  SymbolTable symbols("@ 0\n", /*is_file=*/false);
  TypeParam src;
  src.tokens = {0};
  EXPECT_EQ(Convert(src, symbols).text, " @");
}

TYPED_TEST(ParaformerConvertTest, OnlyMergesDoubleAtSuffix) {
  SymbolTable symbols("a@ 0\nhe@@ 1\nllo 2\n", /*is_file=*/false);
  TypeParam src;
  src.tokens = {0, 1, 2};
  EXPECT_EQ(Convert(src, symbols).text, " a@ hello");
}

}  // namespace
}  // namespace sherpa_onnx
