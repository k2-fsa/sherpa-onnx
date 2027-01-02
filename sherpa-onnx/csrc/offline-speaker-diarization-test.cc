// sherpa-onnx/csrc/offline-speaker-diarization-test.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-speaker-diarization.h"

#include <cstdint>
#include <memory>
#include <vector>

#include "gtest/gtest.h"
#if SHERPA_ONNX_ENABLE_C_API
#include "sherpa-onnx/c-api/cxx-api.h"
#endif
#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/wave-reader.h"

namespace sherpa_onnx {

// Please see .github/scripts/test-speaker-diarization.sh for how to download
// the following files.
static constexpr const char *kSegmentationModel =
    "/tmp/sherpa-onnx-pyannote-segmentation-3-0/model.onnx";
static constexpr const char *kEmbeddingModel =
    "/tmp/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx";
static constexpr const char *kWave = "/tmp/0-four-speakers-zh.wav";

class OfflineSpeakerDiarizationCallbackTest : public ::testing::Test {
 protected:
  void SetUp() override {
    for (const char *f : {kSegmentationModel, kEmbeddingModel, kWave}) {
      if (!FileExists(f)) {
        GTEST_SKIP() << "Test file not found: " << f;
      }
    }

    OfflineSpeakerDiarizationConfig config;
    config.segmentation.pyannote.model = kSegmentationModel;
    config.embedding.model = kEmbeddingModel;
    config.clustering.num_clusters = 4;
    sd_ = std::make_unique<OfflineSpeakerDiarization>(config);

    int32_t sample_rate = 0;
    bool is_ok = false;
    samples_ = ReadWave(kWave, &sample_rate, &is_ok);
    ASSERT_TRUE(is_ok);
    ASSERT_EQ(sample_rate, sd_->SampleRate());
  }

  // Return the number of segments. The callback stops at call stop_at. Use 0 to
  // never stop.
  int32_t Run(int32_t stop_at) {
    num_calls_ = 0;
    auto callback = [this, stop_at](int32_t, int32_t total, void *) -> int32_t {
      num_calls_ += 1;
      num_total_ = total;
      return num_calls_ == stop_at;
    };

    return sd_->Process(samples_.data(), samples_.size(), callback)
        .NumSegments();
  }

  std::unique_ptr<OfflineSpeakerDiarization> sd_;
  std::vector<float> samples_;
  int32_t num_calls_ = 0;
  int32_t num_total_ = 0;
};

TEST_F(OfflineSpeakerDiarizationCallbackTest, Stop) {
  int32_t expected =
      sd_->Process(samples_.data(), samples_.size()).NumSegments();
  EXPECT_GT(expected, 0);

  // never stop
  EXPECT_EQ(Run(0), expected);
  EXPECT_EQ(num_calls_, num_total_);
  ASSERT_GT(num_total_, 2);

  EXPECT_EQ(Run(1), 0);
  EXPECT_EQ(num_calls_, 1);

  // The remaining rows of the embedding matrix are uninitialized and must not
  // be clustered.
  int32_t half = num_total_ / 2;
  EXPECT_EQ(Run(half), 0);
  EXPECT_EQ(num_calls_, half);
}

TEST_F(OfflineSpeakerDiarizationCallbackTest, StopWithOneChunk) {
  // shorter than the segmentation window
  samples_.resize(5 * sd_->SampleRate());

  EXPECT_GT(Run(0), 0);
  EXPECT_EQ(num_total_, 1);

  EXPECT_EQ(Run(1), 0);
  EXPECT_EQ(num_calls_, 1);
}

TEST_F(OfflineSpeakerDiarizationCallbackTest, StopWithCache) {
  auto stream = sd_->CreateStream();
  stream->SetOption("enable_cache", "1");
  stream->AcceptWaveform(sd_->SampleRate(), samples_.data(), samples_.size());

  auto run = [&](int32_t stop_at) {
    num_calls_ = 0;
    auto callback = [this, stop_at](int32_t, int32_t total, void *) -> int32_t {
      num_calls_ += 1;
      num_total_ = total;
      return num_calls_ == stop_at;
    };
    return sd_->Process(stream.get(), callback).NumSegments();
  };

  int32_t expected = Run(0);
  int32_t total = num_total_;
  ASSERT_GT(total, 2);

  EXPECT_EQ(run(total / 2), 0);

  // A stopped run must not leave a partial cache, so both models run again.
  EXPECT_EQ(run(0), expected);
  EXPECT_EQ(num_calls_, total);

  // A cache hit calls the callback once and honors its return value.
  EXPECT_EQ(run(1), 0);
  EXPECT_EQ(num_calls_, 1);
  EXPECT_EQ(num_total_, 1);

  EXPECT_EQ(run(0), expected);
  EXPECT_EQ(num_calls_, 1);
}

#if SHERPA_ONNX_ENABLE_C_API
TEST_F(OfflineSpeakerDiarizationCallbackTest, StopFromCxxApi) {
  cxx::OfflineSpeakerDiarizationConfig config;
  config.segmentation.pyannote.model = kSegmentationModel;
  config.embedding.model = kEmbeddingModel;
  config.clustering.num_clusters = 4;
  auto sd = cxx::OfflineSpeakerDiarization::Create(config);

  int32_t num_calls = 0;
  auto segments = sd.Process(samples_.data(), samples_.size(),
                             [&num_calls](int32_t, int32_t) -> int32_t {
                               num_calls += 1;
                               return 1;
                             });

  EXPECT_TRUE(segments.empty());
  EXPECT_EQ(num_calls, 1);
}
#endif

}  // namespace sherpa_onnx
