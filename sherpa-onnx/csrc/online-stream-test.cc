// sherpa-onnx/csrc/online-stream-test.cc
//
// Copyright (c)  2026  Julian Pscheid

#include "sherpa-onnx/csrc/online-stream.h"

#include <cmath>
#include <limits>
#include <vector>

#include "gtest/gtest.h"
#include "sherpa-onnx/csrc/online-websocket-options.h"
#include "sherpa-onnx/csrc/resample.h"

namespace sherpa_onnx {

TEST(OnlineStream, WebsocketOptionsArePerStream) {
  OnlineStream a(FeatureExtractorConfig{});
  OnlineStream b(FeatureExtractorConfig{});
  ApplyWebsocketStreamOptions("keep_leading_punct=1&remove_cjk_space=0", &a);
  ApplyWebsocketStreamOptions("", &b);
  EXPECT_EQ(a.GetOption("keep_leading_punct"), "1");
  EXPECT_EQ(a.GetOption("remove_cjk_space"), "0");
  EXPECT_FALSE(b.HasOption("keep_leading_punct"));
  EXPECT_FALSE(b.HasOption("remove_cjk_space"));
}

TEST(OnlineStream, WebsocketOptionsAcceptOnlySupportedFlags) {
  OnlineStream stream(FeatureExtractorConfig{});
  ApplyWebsocketStreamOptions(
      "is_final=1&remove_cjk_space&remove_cjk_space=10&keep_leading_punct=1"
      "&keep_leading_punct=0&keep_leading_punct=true",
      &stream);
  EXPECT_FALSE(stream.HasOption("is_final"));
  EXPECT_FALSE(stream.HasOption("remove_cjk_space"));
  EXPECT_EQ(stream.GetOption("keep_leading_punct"), "0");
}

TEST(OnlineStream, NemoAdditiveLogGuard) {
  std::vector<float> audio(16000, 0.0f);
  for (bool nemo_buffered : {false, true}) {
    FeatureExtractorConfig config;
    config.nemo_buffered_capacity = nemo_buffered ? 672 : 0;
    OnlineStream stream(config);
    stream.AcceptWaveform(16000, audio.data(), audio.size());
    EXPECT_TRUE(stream.GetFrames(0, 0).empty());
    auto frames = stream.GetFrames(0, 2);
    float epsilon = std::numeric_limits<float>::epsilon();
    float expected = std::log(nemo_buffered ? epsilon / 2 : epsilon);
    for (float value : frames) {
      EXPECT_NEAR(value, expected, 1e-5);
    }
  }
}

TEST(OnlineStream, StreamingNemoAdditiveLogGuard) {
  // Set by the streaming NeMo CTC and transducer recognizers
  FeatureExtractorConfig config;
  config.use_nemo_log_guard = true;
  OnlineStream stream(config);
  std::vector<float> audio(16000, 0.0f);
  stream.AcceptWaveform(16000, audio.data(), audio.size());
  float expected = std::log(std::numeric_limits<float>::epsilon() / 2);
  for (float value : stream.GetFrames(0, 2)) {
    EXPECT_NEAR(value, expected, 1e-5);
  }
}

TEST(OnlineStream, NemoFlushesResamplerTail) {
  FeatureExtractorConfig config;
  config.nemo_buffered_capacity = 16;
  OnlineStream stream(config);
  std::vector<float> audio(4803);
  for (int32_t i = 0; i < audio.size(); ++i) {
    audio[i] = 0.1 * std::sin(0.037 * i);
  }
  stream.AcceptWaveform(48000, audio.data(), 2401);
  stream.AcceptWaveform(48000, audio.data() + 2401, audio.size() - 2401);
  EXPECT_EQ(stream.NumFramesReady(), 9);
  stream.InputFinished();
  EXPECT_EQ(stream.NumFramesReady(), 10);
  EXPECT_EQ(stream.NumTrailingSamples(), 1);

  LinearResample resampler(48000, 16000, 0.99 * 0.5 * 16000, 6);
  std::vector<float> resampled;
  resampler.Resample(audio.data(), 2401, false, &resampled);
  std::vector<float> last;
  resampler.Resample(audio.data() + 2401, audio.size() - 2401, true, &last);
  resampled.insert(resampled.end(), last.begin(), last.end());
  ASSERT_EQ(resampled.size(), 1601);
  OnlineStream reference(config);
  reference.AcceptWaveform(16000, resampled.data(), resampled.size());
  reference.InputFinished();
  EXPECT_EQ(stream.GetBufferedFeatures(0, 10, true, nullptr),
            reference.GetBufferedFeatures(0, 10, true, nullptr));
}

TEST(OnlineStream, ParaformerSegmentAfterReset) {
  OnlineStream stream;
  stream.GetParaformerResult().tokens = {1};
  stream.GetParaformerFeatCache() = {0.5f};
  stream.GetNumProcessedFrames() = 60;
  stream.ResetParaformer();

  int32_t segment = 0;
  int32_t frames_since_start = 0;
  auto result = stream.CopyParaformerResult(&segment, &frames_since_start);
  EXPECT_TRUE(result.tokens.empty());
  EXPECT_EQ(segment, 1);
  EXPECT_EQ(frames_since_start, 60);
  EXPECT_EQ(stream.GetParaformerFeatCache(), std::vector<float>{0.5f});

  // Silence advances the frame offset without consuming a segment ID.
  stream.GetNumProcessedFrames() = 60;
  stream.ResetParaformer();
  stream.CopyParaformerResult(&segment, &frames_since_start);
  EXPECT_EQ(segment, 1);
  EXPECT_EQ(frames_since_start, 120);
}

TEST(OnlineStream, LastFrameAfterReset) {
  OnlineStream stream(FeatureExtractorConfig{});
  std::vector<float> audio(16000, 0.1f);
  stream.AcceptWaveform(16000, audio.data(), audio.size());
  stream.GetNumProcessedFrames() = 40;
  stream.Reset();
  stream.InputFinished();
  int32_t ready = stream.NumFramesReady();
  ASSERT_GT(ready, 0);
  EXPECT_TRUE(stream.IsLastFrame(ready - 1));
  EXPECT_FALSE(stream.IsLastFrame(ready - 2));
}

TEST(OnlineStream, RetainedLeftContextAfterReset) {
  OnlineStream stream(FeatureExtractorConfig{});
  std::vector<float> audio(16000, 0.1f);
  stream.AcceptWaveform(16000, audio.data(), audio.size());
  auto before = stream.GetFrames(10, 30);
  stream.GetNumProcessedFrames() = 40;
  stream.Reset();
  auto after = stream.GetFrames(-30, 30);
  EXPECT_EQ(before, after);
  EXPECT_EQ(stream.GetNumFramesSinceStart(), 40);
  EXPECT_EQ(stream.GetNumProcessedFrames(), 0);
}

}  // namespace sherpa_onnx
