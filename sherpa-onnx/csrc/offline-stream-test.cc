// sherpa-onnx/csrc/offline-stream-test.cc
//
// Copyright (c)  2026  Javier Martinez

#include "sherpa-onnx/csrc/offline-stream.h"

#include <cmath>
#include <vector>

#include "gtest/gtest.h"

namespace sherpa_onnx {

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

TEST(OfflineStream, CohereNemoFbank) {
  FeatureExtractorConfig config;
  config.sampling_rate = 16000;
  config.feature_dim = 128;
  config.low_freq = 0;
  config.high_freq = 8000;
  config.use_nemo_fbank = true;
  config.nemo_sample_variance = true;
  config.nemo_normalize_type = "per_feature";
  config.dither = 0;
  config.normalize_samples = true;
  config.remove_dc_offset = false;
  config.window_type = "hann";
  config.is_librosa = true;

  std::vector<float> samples(517);
  for (int32_t i = 0; i != static_cast<int32_t>(samples.size()); ++i) {
    samples[i] = 0.1f * std::sin(i * 0.07f);
  }
  samples.front() = 0.7f;
  samples.back() = -0.8f;

  OfflineStream stream(config);
  stream.AcceptWaveform(16000, samples.data(), samples.size());

  const auto features = stream.GetFrames();
  ASSERT_EQ(features.size(), 3 * 128);

  const std::vector<int32_t> bins = {0, 10, 30, 60, 90, 110, 127};
  /* The fixture below comes from this independent PyTorch/librosa reference.
     It intentionally prints a C++ vector so the values can be regenerated
     and copied into this test when the feature implementation changes:

       import numpy as np, torch, librosa
       x = (0.1 * np.sin(np.arange(517) * 0.07)).astype(np.float32)
       x[0], x[-1] = 0.7, -0.8
       x = torch.from_numpy(np.r_[x[:1], x[1:] - 0.97 * x[:-1]])
       s = torch.stft(
           x, 512, hop_length=160, win_length=400,
           window=torch.hann_window(400, periodic=False), center=True,
           pad_mode="constant", return_complex=True)
       mel = torch.from_numpy(librosa.filters.mel(
           sr=16000, n_fft=512, n_mels=128, fmin=0, fmax=8000))
       y = torch.log(mel @ (s.abs() ** 2) + 2 ** -24)[:, :517 // 160].T
       mean = y.mean(0)
       var = ((y - mean) ** 2).sum(0) / (len(y) - 1)
       y = (y - mean) / (torch.sqrt(var) + 1e-5)
       bins = [0, 10, 30, 60, 90, 110, 127]
       print("const std::vector<float> expected = {")
       for row in y:
           values = ", ".join(f"{row[i].item():.7f}f" for i in bins)
           print("    " + values + ",")
       print("};")

     The generated rows are frame-major and contain the bins listed above. */
  const std::vector<float> expected = {
      1.1415911f,  1.1511884f,  0.9894670f,  0.9363831f,  0.9005002f,
      0.8831466f,  0.8763524f,  -0.4205608f, -0.4977490f, 0.0207386f,
      0.1169465f,  0.1757064f,  0.2026597f,  0.2129781f,  -0.7210299f,
      -0.6534393f, -1.0102062f, -1.0533295f, -1.0762064f, -1.0858063f,
      -1.0893306f,
  };

  for (int32_t t = 0; t != 3; ++t) {
    for (int32_t i = 0; i != static_cast<int32_t>(bins.size()); ++i) {
      EXPECT_NEAR(features[t * 128 + bins[i]], expected[t * bins.size() + i],
                  1e-4f);
    }
  }

  EXPECT_EQ(stream.GetFrames(), features);
}

TEST(OfflineStream, CohereNemoFbankShortAudio) {
  FeatureExtractorConfig config;
  config.sampling_rate = 16000;
  config.feature_dim = 128;
  config.low_freq = 0;
  config.high_freq = 8000;
  config.use_nemo_fbank = true;
  config.nemo_sample_variance = true;
  config.nemo_normalize_type = "per_feature";

  std::vector<float> samples(319, 0.1f);
  OfflineStream stream(config);
  stream.AcceptWaveform(16000, samples.data(), samples.size());
  EXPECT_TRUE(stream.GetFrames().empty());
}

}  // namespace sherpa_onnx
