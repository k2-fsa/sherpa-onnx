// sherpa-onnx/csrc/offline-stream-test.cc
//
// Copyright (c)  2026  Javier Martinez
// Copyright (c)  2026  mitsu-h

#include "sherpa-onnx/csrc/offline-stream.h"

#include <cstdint>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"

namespace sherpa_onnx {

TEST(OfflineRecognitionResult, SerializesNBestHypotheses) {
  OfflineRecognitionResult result;
  result.text = "top one";
  result.tokens = {"top", " one"};

  OfflineRecognitionHypothesis first;
  first.text = "top one";
  first.tokens = {"top", " one"};
  first.timestamps = {0.0f, 0.4f};
  first.ys_log_probs = {-0.1f, -0.2f};
  first.score = -0.15;

  OfflineRecognitionHypothesis second;
  second.text = "top won";
  second.tokens = {"top", " won"};
  second.timestamps = {0.0f, 0.4f};
  second.ys_log_probs = {-0.1f, -0.3f};
  second.score = -0.2;

  result.hypotheses = {first, second};

  std::string json = result.AsJsonString();
  EXPECT_NE(json.find("\"hypotheses\": [{"), std::string::npos);
  EXPECT_NE(json.find("\"text\": \"top one\""), std::string::npos);
  EXPECT_NE(json.find("\"text\": \"top won\""), std::string::npos);
  EXPECT_NE(json.find("\"score\": -0.150000"), std::string::npos);
  EXPECT_NE(json.find("\"score\": -0.200000"), std::string::npos);
}

TEST(OfflineRecognitionResult, SerializesEmptyHypothesisList) {
  OfflineRecognitionResult result;
  std::string json = result.AsJsonString();
  EXPECT_NE(json.find("\"hypotheses\": []"), std::string::npos);
}

TEST(OfflineRecognitionResult, EscapesNBestTextAndTokens) {
  std::string text = "\"quoted\" \\ path / 你好 🌍";
  for (int32_t c = 0; c < 0x20; ++c) {
    text.push_back(static_cast<char>(c));
  }
  text += "after controls";

  OfflineRecognitionHypothesis hypothesis;
  hypothesis.text = text;
  hypothesis.tokens = {"first", text, "last"};
  for (int32_t c = 0; c < 0x20; ++c) {
    hypothesis.tokens.emplace_back(1, static_cast<char>(c));
  }

  OfflineRecognitionResult result;
  result.hypotheses = {hypothesis};

  auto json = nlohmann::json::parse(result.AsJsonString(), nullptr, false);
  ASSERT_FALSE(json.is_discarded());
  ASSERT_EQ(json["hypotheses"].size(), 1);
  EXPECT_EQ(json["hypotheses"][0]["text"].get<std::string>(), text);
  EXPECT_EQ(json["hypotheses"][0]["tokens"].get<std::vector<std::string>>(),
            hypothesis.tokens);
}

TEST(OfflineStream, SpeakerDiarizationKeepsSamples) {
  std::vector<float> samples = {0.1, -0.2, 0.3, -0.4, 0.5};

  OfflineStream stream(SpeakerDiarizationTag{});
  stream.AcceptWaveform(16000, samples.data(), samples.size());

  EXPECT_EQ(stream.GetFrames(), samples);
}

TEST(OfflineStream, SpeakerDiarizationResamples) {
  std::vector<float> samples(8000, 0.1);

  OfflineStream stream(SpeakerDiarizationTag{});
  stream.AcceptWaveform(8000, samples.data(), samples.size());

  EXPECT_NEAR(stream.GetFrames().size(), 16000, 10);
}

}  // namespace sherpa_onnx
