// sherpa-onnx/csrc/kaldi-stream-state-test.cc
//
// Copyright (c)  2026  Xiaomi Corporation
#include "sherpa-onnx/csrc/kaldi-stream-state.h"

#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <vector>

#include "gtest/gtest.h"
#include "sherpa-onnx/csrc/online-recognizer-kaldi-impl.h"

namespace sherpa_onnx {

TEST(KaldiStreamState, IvectorHistoryMatchesLoopedRequests) {
  // Build the reference by enumerating Kaldi's new input ranges and assigning
  // each rounded time only on its first request. Exercise right contexts both
  // smaller and larger than a chunk, as well as overlapping negative times.
  for (int32_t chunk : {3, 24, 36}) {
    for (int32_t right : {0, 14, 57}) {
      for (int32_t left : {0, 27, 84}) {
        KaldiIvectorHistory history;
        std::map<int32_t, float> assigned;
        for (int32_t c = 0; c != 30; ++c) {
          int32_t begin = c == 0 ? -left : c * chunk + right;
          int32_t end = (c + 1) * chunk + right;
          for (int32_t t = begin; t < end; ++t) {
            int32_t rounded = t - ((t % chunk + chunk) % chunk);
            assigned.emplace(rounded, static_cast<float>(c + 1));
          }
          khg::FloatVector ivector(2);
          ivector << c + 1, -(c + 1);
          int32_t start = c * chunk - left;
          auto window = history.GetWindow(ivector, chunk, right, start,
                                          left + chunk + right);
          for (int32_t i = 0; i != window.rows(); ++i) {
            int32_t t = start + i;
            int32_t rounded = t - ((t % chunk + chunk) % chunk);
            ASSERT_EQ(window(i, 0), assigned.at(rounded));
            ASSERT_EQ(window(i, 1), -assigned.at(rounded));
          }
        }
      }
    }
  }
}

TEST(KaldiStreamState, GetChunkSize) {
  // already on the grid: unchanged
  EXPECT_EQ(GetChunkSize(24, 3, 3), 24);
  EXPECT_EQ(GetChunkSize(24, 1, 1), 24);

  // rounded up to the subsampling factor
  EXPECT_EQ(GetChunkSize(25, 1, 3), 27);

  // rounded up to the network modulus
  EXPECT_EQ(GetChunkSize(25, 3, 1), 27);
  EXPECT_EQ(GetChunkSize(20, 7, 1), 21);
  EXPECT_EQ(GetChunkSize(25, 4, 3), 36);
}

TEST(KaldiStreamState, InvalidChunkSize) {
  EXPECT_THROW(GetChunkSize(0, 3, 3), std::invalid_argument);
  EXPECT_THROW(GetChunkSize(-24, 3, 3), std::invalid_argument);
  EXPECT_THROW(GetChunkSize(24, 0, 3), std::invalid_argument);
  EXPECT_THROW(GetChunkSize(24, -3, 3), std::invalid_argument);
  EXPECT_THROW(GetChunkSize(24, 3, 0), std::invalid_argument);
}

TEST(KaldiStreamState, LeftPaddingUsesInputFrames) {
  KaldiModelMetaData meta;
  meta.frame_subsampling_factor = 3;
  meta.left_context = 7;
  EXPECT_EQ(meta.NumLeftPadFrames(), 9);
  meta.left_context = 0;
  EXPECT_EQ(meta.NumLeftPadFrames(), 0);
}

TEST(KaldiStreamState, DecodableRowsReadyWhileLive) {
  // a chunk needs its right context to be observed
  EXPECT_EQ(DecodableRowsReady(20, false, 24, 14, 3), 0);
  EXPECT_EQ(DecodableRowsReady(37, false, 24, 14, 3), 0);
  EXPECT_EQ(DecodableRowsReady(38, false, 24, 14, 3), 8);
  EXPECT_EQ(DecodableRowsReady(1000, false, 24, 14, 3),
            ((1000 - 14) / 24) * 24 / 3);
}

TEST(KaldiStreamState, DecodableRowsReadyAfterFlush) {
  // every row of the input, including the last partial chunk
  EXPECT_EQ(DecodableRowsReady(38, true, 24, 14, 3), (38 + 2) / 3);
  EXPECT_EQ(DecodableRowsReady(1, true, 24, 14, 3), 1);
  EXPECT_EQ(DecodableRowsReady(0, true, 24, 14, 3), 0);
}

class KaldiStreamingModelTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const char *model_dir = std::getenv("SHERPA_ONNX_TEST_KALDI_MODEL_DIR");
    if (!model_dir) {
      GTEST_SKIP()
          << "Set SHERPA_ONNX_TEST_KALDI_MODEL_DIR to an exported model";
    }
    OnlineRecognizerConfig config;
    config.model_config.kaldi.model_dir = model_dir;
    // fires as soon as any trailing silence is decoded
    config.endpoint_config.rule1.min_trailing_silence = 0.01;
    recognizer_ = std::make_unique<OnlineRecognizerKaldiImpl>(config);
  }

  void DecodeReady(OnlineStream *stream) {
    while (recognizer_->IsReady(stream)) {
      OnlineStream *streams[] = {stream};
      recognizer_->DecodeStreams(streams, 1);
    }
  }

  std::unique_ptr<OnlineRecognizerKaldiImpl> recognizer_;
};

TEST_F(KaldiStreamingModelTest, ResetAdvancesFeatureOffset) {
  auto stream = recognizer_->CreateStream();
  std::vector<float> samples(16000, 0.0f);
  stream->AcceptWaveform(16000, samples.data(), samples.size());
  DecodeReady(stream.get());
  int32_t processed = stream->GetNumProcessedFrames();
  int32_t ready = stream->NumFramesReady();
  ASSERT_GT(processed, 0);
  recognizer_->Reset(stream.get());
  EXPECT_EQ(stream->GetNumFramesSinceStart(), processed);
  EXPECT_EQ(stream->NumFramesReady(), ready - processed);
  EXPECT_EQ(stream->GetNumProcessedFrames(), 0);
  EXPECT_EQ(stream->GetKaldiStreamState()->num_rows_decoded, 0);
  EXPECT_FALSE(recognizer_->IsEndpoint(stream.get()));
  stream->AcceptWaveform(16000, samples.data(), samples.size());
  DecodeReady(stream.get());
  EXPECT_GT(stream->GetNumProcessedFrames(), 0);
}

TEST_F(KaldiStreamingModelTest, FlushAndResetDoNotReplayInput) {
  auto stream = recognizer_->CreateStream();
  std::vector<float> samples(16001, 0.0f);
  stream->AcceptWaveform(16000, samples.data(), samples.size());
  stream->InputFinished();
  DecodeReady(stream.get());
  EXPECT_TRUE(stream->GetKaldiStreamState()->finalized);
  EXPECT_EQ(stream->GetNumProcessedFrames(), stream->NumFramesReady());
  EXPECT_NO_THROW(recognizer_->IsEndpoint(stream.get()));
  recognizer_->Reset(stream.get());
  EXPECT_EQ(stream->NumFramesReady(), 0);
  DecodeReady(stream.get());
  EXPECT_TRUE(stream->GetKaldiStreamState()->finalized);
  EXPECT_TRUE(recognizer_->GetResult(stream.get()).text.empty());
}

TEST_F(KaldiStreamingModelTest, EmptyInputFinalizesOnce) {
  auto stream = recognizer_->CreateStream();
  stream->InputFinished();
  EXPECT_TRUE(recognizer_->IsReady(stream.get()));
  DecodeReady(stream.get());
  EXPECT_TRUE(stream->GetKaldiStreamState()->finalized);
  EXPECT_FALSE(recognizer_->IsReady(stream.get()));
  EXPECT_TRUE(recognizer_->GetResult(stream.get()).text.empty());
}

TEST_F(KaldiStreamingModelTest, RejectsInvalidChunkOption) {
  auto stream = recognizer_->CreateStream();
  stream->SetOption("frames_per_chunk", "0");
  EXPECT_THROW(recognizer_->IsReady(stream.get()), std::invalid_argument);
}

TEST_F(KaldiStreamingModelTest, TrailingSilenceUsesFirstDecodedChunk) {
  auto stream = recognizer_->CreateStream();
  std::vector<float> samples(160, 0.0f);
  for (int32_t step = 0; step != 100 && !recognizer_->IsReady(stream.get());
       ++step) {
    stream->AcceptWaveform(16000, samples.data(), samples.size());
  }
  ASSERT_TRUE(recognizer_->IsReady(stream.get()));
  DecodeReady(stream.get());
  EXPECT_TRUE(recognizer_->IsEndpoint(stream.get()));
}

}  // namespace sherpa_onnx
