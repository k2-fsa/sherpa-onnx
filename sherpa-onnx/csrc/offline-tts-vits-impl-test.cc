// sherpa-onnx/csrc/offline-tts-vits-impl-test.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-tts-vits-impl.h"

#include <cstdint>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

TEST(OfflineTtsVitsImpl, ReplacePunctuations) {
  EXPECT_EQ(OfflineTtsVitsImpl::ReplacePunctuations("Wait… really？"),
            "Wait... really?");

  EXPECT_EQ(OfflineTtsVitsImpl::ReplacePunctuations("好的，走吧。真的！"),
            "好的,走吧.真的!");

  EXPECT_EQ(OfflineTtsVitsImpl::ReplacePunctuations("أنت هنا؟ نعم، هنا؛"),
            "أنت هنا? نعم, هنا;");

  EXPECT_EQ(OfflineTtsVitsImpl::ReplacePunctuations("ना। हाँ॥"), "ना. हाँ.");

  EXPECT_EQ(OfflineTtsVitsImpl::ReplacePunctuations("Wait—really"),
            "Wait,really");

  // ASCII text is left as it is
  EXPECT_EQ(OfflineTtsVitsImpl::ReplacePunctuations("Hello, world. Yes?"),
            "Hello, world. Yes?");
}

TEST(OfflineTtsVitsImpl, SplitIntoSentences) {
  using Sentences = std::vector<std::string>;

  EXPECT_EQ(OfflineTtsVitsImpl::SplitIntoSentences("Hello. How are you?"),
            (Sentences{"Hello.", " How are you?"}));

  // A run of marks stays with its sentence
  EXPECT_EQ(OfflineTtsVitsImpl::SplitIntoSentences("Wait... really?!"),
            (Sentences{"Wait...", " really?!"}));

  // Pieces with punctuation only are dropped
  EXPECT_EQ(OfflineTtsVitsImpl::SplitIntoSentences("...Hello. . . World."),
            (Sentences{"Hello.", " World."}));

  EXPECT_EQ(OfflineTtsVitsImpl::SplitIntoSentences("Hello. , "),
            (Sentences{"Hello."}));

  EXPECT_TRUE(OfflineTtsVitsImpl::SplitIntoSentences("?!").empty());

  // Text without a final mark is kept
  EXPECT_EQ(OfflineTtsVitsImpl::SplitIntoSentences("Hello; no end"),
            (Sentences{"Hello;", " no end"}));
}

TEST(OfflineTtsVitsImpl, HasPhonemes) {
  auto to_codepoints = [](const std::string &s) {
    std::u32string u32 = Utf8ToUtf32(s);
    return std::vector<int32_t>(u32.begin(), u32.end());
  };

  EXPECT_TRUE(OfflineTtsVitsImpl::HasPhonemes(to_codepoints("wˈeɪt...")));
  EXPECT_FALSE(OfflineTtsVitsImpl::HasPhonemes(to_codepoints("?")));
  EXPECT_FALSE(OfflineTtsVitsImpl::HasPhonemes(to_codepoints(" ., !")));
  EXPECT_FALSE(OfflineTtsVitsImpl::HasPhonemes({}));
}

}  // namespace sherpa_onnx
