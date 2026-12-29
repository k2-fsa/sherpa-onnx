// sherpa-onnx/csrc/offline-recognizer-cohere-transcribe-impl-test.cc
//
// Copyright (c)  2026  kyo-zzz

#include "sherpa-onnx/csrc/offline-recognizer-cohere-transcribe-impl.h"

#include <string>
#include <thread>
#include <vector>

#include "gtest/gtest.h"

namespace sherpa_onnx {

// DecodeStreams() returns an empty transcript for digitally silent audio so
// that the decoder cannot hallucinate sentences for it (measured: 7 of 8
// supported languages hallucinate, e.g. "Herr Präsident, meine Damen und
// Herren!" for de). These tests cover the silence detector.
TEST(CohereHasSignal, SilenceVsSignal) {
  float unused = 0;
  EXPECT_FALSE(CohereHasSignal(&unused, 0));

  // digital silence: normalized features stay far below the threshold
  std::vector<float> silence = {0.0f, 0.05f, -0.087f, 0.02f};
  EXPECT_FALSE(CohereHasSignal(silence.data(), silence.size()));

  // any audio with content is well above it
  std::vector<float> signal = {0.0f, 0.05f, -1.5f, 0.02f};
  EXPECT_TRUE(CohereHasSignal(signal.data(), signal.size()));
}

TEST(CohereHasSignal, EmptyFeaturesAreNotSignal) {
  float unused = 0;
  EXPECT_FALSE(CohereHasSignal(&unused, 0));
}

TEST(CohereHasSignal, ThresholdIsStrict) {
  // the comparison is strictly greater-than, so a value equal to
  // kCohereSilenceFeatureAbsMax still counts as silent
  std::vector<float> below = {0.999f};
  EXPECT_FALSE(CohereHasSignal(below.data(), below.size()));

  std::vector<float> exact = {1.0f};
  EXPECT_FALSE(CohereHasSignal(exact.data(), exact.size()));

  std::vector<float> above = {1.001f};
  EXPECT_TRUE(CohereHasSignal(above.data(), above.size()));
}

TEST(CohereHasSignal, LoudSingleSampleIsSignal) {
  std::vector<float> features(1024, 0.001f);
  features[512] = 3.0f;
  EXPECT_TRUE(CohereHasSignal(features.data(), features.size()));
}

TEST(IsValidCohereTranscribeLanguage, AcceptsAuto) {
  EXPECT_TRUE(IsValidCohereTranscribeLanguage("auto"));
}

TEST(IsValidCohereTranscribeLanguage, AcceptsSupportedLanguages) {
  for (const char *language :
       {"ar", "de", "el", "en", "es", "fr", "it",
        "ja", "ko", "nl", "pl", "pt", "vi", "zh"}) {
    EXPECT_TRUE(IsValidCohereTranscribeLanguage(language)) << language;
  }
}

TEST(IsValidCohereTranscribeLanguage, RejectsInvalidLanguages) {
  EXPECT_FALSE(IsValidCohereTranscribeLanguage(""));
  EXPECT_FALSE(IsValidCohereTranscribeLanguage("xx"));
  EXPECT_FALSE(IsValidCohereTranscribeLanguage("eng"));
  EXPECT_FALSE(IsValidCohereTranscribeLanguage("en-US"));
  EXPECT_FALSE(IsValidCohereTranscribeLanguage("EN"));
  EXPECT_FALSE(IsValidCohereTranscribeLanguage("Auto"));
  EXPECT_FALSE(IsValidCohereTranscribeLanguage("AUTO"));
  EXPECT_FALSE(IsValidCohereTranscribeLanguage(" en"));
  EXPECT_FALSE(IsValidCohereTranscribeLanguage("en "));
}

TEST(CohereTranscribePromptStrings, V2AutoUsesUnklang) {
  std::vector<std::string> expected = {"\xe2\x96\x81", "<|startofcontext|>",
                                       "<|startoftranscript|>", "<|pnc|>",
                                       "<|verbatim|>", "<|unklang|>"};

  EXPECT_EQ(CohereTranscribePromptStrings(true, "auto", true, true), expected);
}

TEST(CohereTranscribePromptStrings, V2ExplicitLanguageIsTemplated) {
  std::vector<std::string> expected = {"\xe2\x96\x81", "<|startofcontext|>",
                                       "<|startoftranscript|>", "<|pnc|>",
                                       "<|verbatim|>", "<|zh|>"};

  EXPECT_EQ(CohereTranscribePromptStrings(true, "zh", true, true), expected);
}

TEST(CohereTranscribePromptStrings, V2DefaultPromptIsPreserved) {
  std::vector<std::string> expected = {"\xe2\x96\x81", "<|startofcontext|>",
                                       "<|startoftranscript|>", "<|pnc|>",
                                       "<|verbatim|>", "<|en|>"};

  EXPECT_EQ(CohereTranscribePromptStrings(true, "en", true, true), expected);
}

TEST(CohereTranscribePromptStrings, V2PunctAndItnHaveNoEffect) {
  // The v2 prompt template has no punctuation or ITN slot: <|pnc|> is a
  // fixed literal and <|verbatim|> is the transcript_mode slot, so neither
  // flag may change the v2 prompt.
  std::vector<std::string> expected = {"\xe2\x96\x81", "<|startofcontext|>",
                                       "<|startoftranscript|>", "<|pnc|>",
                                       "<|verbatim|>", "<|en|>"};

  EXPECT_EQ(CohereTranscribePromptStrings(true, "en", true, false), expected);
  EXPECT_EQ(CohereTranscribePromptStrings(true, "en", false, true), expected);
  EXPECT_EQ(CohereTranscribePromptStrings(true, "en", false, false),
            expected);
}

TEST(CohereTranscribePromptStrings, V2TranscriptModes) {
  for (const auto &language : {"en", "auto"}) {
    auto verbatim = CohereTranscribePromptStrings(
        true, language, true, true, "verbatim");
    auto clean = CohereTranscribePromptStrings(
        true, language, true, true, "clean");
    ASSERT_EQ(verbatim.size(), 6);
    ASSERT_EQ(clean.size(), 6);
    EXPECT_EQ(verbatim[4], "<|verbatim|>");
    EXPECT_EQ(clean[4], "<|clean|>");
    clean[4] = verbatim[4];
    EXPECT_EQ(clean, verbatim);
  }
  for (const auto &mode : {"", "Clean", "unknown"}) {
    EXPECT_TRUE(CohereTranscribePromptStrings(
        true, "en", true, true, mode).empty());
  }
  EXPECT_EQ(CohereTranscribePromptStrings(false, "en", true, true, "clean"),
            CohereTranscribePromptStrings(false, "en", true, true));
}

TEST(CohereTranscribePromptStrings, V1AutoIsRejected) {
  EXPECT_TRUE(CohereTranscribePromptStrings(false, "auto", true, true).empty());
}

TEST(CohereTranscribePromptStrings, V1PunctItnMatrix) {
  std::vector<std::string> expected_on = {"<|startofcontext|>",
                                          "<|startoftranscript|>",
                                          "<|emo:undefined|>", "<|en|>",
                                          "<|en|>",           "<|pnc|>",
                                          "<|itn|>",
                                          "<|notimestamp|>", "<|nodiarize|>"};
  std::vector<std::string> expected_off = {"<|startofcontext|>",
                                           "<|startoftranscript|>",
                                           "<|emo:undefined|>", "<|en|>",
                                           "<|en|>",           "<|nopnc|>",
                                           "<|noitn|>",
                                           "<|notimestamp|>", "<|nodiarize|>"};

  EXPECT_EQ(CohereTranscribePromptStrings(false, "en", true, true),
            expected_on);
  EXPECT_EQ(CohereTranscribePromptStrings(false, "en", false, false),
            expected_off);

  auto mixed = CohereTranscribePromptStrings(false, "en", true, false);
  ASSERT_EQ(mixed.size(), 9);
  EXPECT_EQ(mixed[5], "<|pnc|>");
  EXPECT_EQ(mixed[6], "<|noitn|>");

  auto mixed_off_on = CohereTranscribePromptStrings(false, "en", false, true);
  ASSERT_EQ(mixed_off_on.size(), 9);
  EXPECT_EQ(mixed_off_on[5], "<|nopnc|>");
  EXPECT_EQ(mixed_off_on[6], "<|itn|>");
}

TEST(CohereTranscribePromptStrings, ConcurrentCallsAreConsistent) {
  const std::vector<std::string> languages = {"en", "auto", "zh", "fr"};
  const std::vector<std::string> last_tokens = {"<|en|>", "<|unklang|>",
                                                "<|zh|>", "<|fr|>"};
  std::vector<std::thread> threads;
  for (int32_t t = 0; t < 4; ++t) {
    threads.emplace_back([t, &languages, &last_tokens]() {
      for (int32_t i = 0; i < 200; ++i) {
        auto prompt = CohereTranscribePromptStrings(
            true, languages[t], true, true);
        ASSERT_EQ(prompt.size(), 6);
        EXPECT_EQ(prompt.back(), last_tokens[t]);
        EXPECT_TRUE(IsValidCohereTranscribeLanguage(languages[t]));
      }
    });
  }
  for (auto &thread : threads) {
    thread.join();
  }
}

}  // namespace sherpa_onnx
