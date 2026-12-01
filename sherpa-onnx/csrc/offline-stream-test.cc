// sherpa-onnx/csrc/offline-stream-test.cc
//
// Copyright (c)  2026  Javier Martinez

#include "sherpa-onnx/csrc/offline-stream.h"

#include <vector>

#include "gtest/gtest.h"
#include "sherpa-onnx/csrc/features.h"

namespace sherpa_onnx {
namespace {

class OfflineStreamFrameOptions : public testing::TestWithParam<bool> {
 protected:
  void ExpectMatchingFeatures(FeatureExtractorConfig config) {
    config.is_mfcc = GetParam();
    config.snip_edges = true;
    // One 25 ms frame at 16 kHz. Its 400 samples give different FFT sizes
    // with and without power-of-two padding.
    std::vector<float> samples(400);
    for (int i = 0; i < 400; ++i) {
      samples[i] = (i % 23 - 11) * 0.05f;
    }

    FeatureExtractor reference(config);
    reference.AcceptWaveform(config.sampling_rate, samples.data(),
                             samples.size());
    reference.InputFinished();
    ASSERT_EQ(reference.NumFramesReady(), 1);

    OfflineStream stream(config);
    stream.AcceptWaveform(config.sampling_rate, samples.data(), samples.size());
    EXPECT_EQ(stream.GetFrames(), reference.GetFrames(0, 1));
  }
};

TEST_P(OfflineStreamFrameOptions, Defaults) { ExpectMatchingFeatures({}); }

TEST_P(OfflineStreamFrameOptions, ZeroPreemphasis) {
  FeatureExtractorConfig config;
  config.preemph_coeff = 0.0f;
  ExpectMatchingFeatures(config);
}

TEST_P(OfflineStreamFrameOptions, UnpaddedFft) {
  FeatureExtractorConfig config;
  config.round_to_power_of_two = false;
  ExpectMatchingFeatures(config);
}

INSTANTIATE_TEST_SUITE_P(Fbank, OfflineStreamFrameOptions,
                         testing::Values(false));
INSTANTIATE_TEST_SUITE_P(Mfcc, OfflineStreamFrameOptions,
                         testing::Values(true));

}  // namespace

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
