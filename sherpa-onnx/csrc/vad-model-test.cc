// sherpa-onnx/csrc/vad-model-test.cc
//
// Copyright (c) 2026 Xiaomi Corporation

#include "sherpa-onnx/csrc/vad-model.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/online-stream.h"
#include "sherpa-onnx/csrc/vad-stream-state.h"
#include "sherpa-onnx/csrc/voice-activity-detector.h"

namespace sherpa_onnx {

// Move a fresh stream's timeline without allocating or decoding days of audio.
// Keep this access in the tests instead of adding a public VAD seek operation.
class VadStreamStateTestPeer {
 public:
  static void SetPosition(VadStreamState *state, int64_t position) {
    state->buffer_ = CircularBuffer(60 * state->sample_rate_, position);
    state->model_state_.current_sample = position;
  }

  static void SetThreshold(VadStreamState *state, float threshold) {
    state->config_.silero_vad.threshold = threshold;
    state->config_.ten_vad.threshold = threshold;
    state->config_.fire_red_vad.threshold = threshold;
  }

  static const VadModelState &ModelState(const VadStreamState &state) {
    return state.model_state_;
  }

  static size_t BufferedSamples(const VadStreamState &state) {
    return state.samples_.size();
  }
};

namespace {

struct ModelFile {
  const char *name;
  const char *type;
  const char *filename;
};

class VadLongRunningTest : public ::testing::TestWithParam<ModelFile> {
 protected:
  void SetUp() override {
    const auto &param = GetParam();
    if (!FileExists(param.filename)) {
      GTEST_SKIP() << "Optional VAD model not found: " << param.filename;
    }

    std::string type = param.type;
    if (type == "silero") {
      config_.silero_vad.model = param.filename;
      config_.silero_vad.min_silence_duration = 0.25f;
    } else if (type == "ten") {
      config_.ten_vad.model = param.filename;
      config_.ten_vad.min_silence_duration = 0.25f;
    } else if (type == "fire_red") {
      config_.fire_red_vad.model = param.filename;
    } else {
      GTEST_FAIL() << "Unknown VAD model type: " << type;
    }

    model_ = VadModel::Create(config_);
    ASSERT_NE(model_, nullptr);
    sample_rate_ = model_->SampleRate();
  }

  int64_t NearInt32Overflow() const {
    return static_cast<int64_t>(std::numeric_limits<int32_t>::max()) -
           3 * sample_rate_;
  }

  int64_t AfterDays(int32_t days) const {
    return static_cast<int64_t>(days) * 24 * 60 * 60 * sample_rate_;
  }

  void CompareModelStates(const VadModelState &baseline,
                          const VadModelState &shifted, int64_t offset) {
    EXPECT_EQ(shifted.current_sample, baseline.current_sample + offset);
    EXPECT_EQ(shifted.temp_start,
              baseline.temp_start == 0 ? 0 : baseline.temp_start + offset);
    EXPECT_EQ(shifted.temp_end,
              baseline.temp_end == 0 ? 0 : baseline.temp_end + offset);
    EXPECT_EQ(shifted.triggered, baseline.triggered);
    EXPECT_EQ(shifted.state_shapes, baseline.state_shapes);
    EXPECT_EQ(shifted.states, baseline.states);
    EXPECT_EQ(shifted.last_sample, baseline.last_sample);
    EXPECT_EQ(shifted.last_features, baseline.last_features);
  }

  void CheckModel(int64_t offset) {
    VadModelState baseline;
    baseline.current_sample = 2 * sample_rate_;
    VadModelState shifted = baseline;
    shifted.current_sample += offset;

    std::vector<float> samples(model_->WindowSize(), 0.05f);
    std::fill(samples.begin() + samples.size() / 2, samples.end(), -0.05f);

    // Use real model inference, but force speech/silence decisions so every
    // model exercises minimum durations and both smoothing transitions.
    // These thresholds are deliberately outside the normal configuration range.
    int32_t num_windows = sample_rate_ / model_->WindowShift() + 1;
    const float thresholds[] = {-1.0f, 2.0f, -1.0f};
    for (int32_t phase = 0; phase != 3; ++phase) {
      float threshold = thresholds[phase];
      model_->SetThreshold(threshold);

      bool speech = false;
      bool saw_speech = false;
      bool saw_silence = false;
      for (int32_t i = 0; i != num_windows; ++i) {
        speech = model_->IsSpeech(samples.data(), samples.size(), &baseline);
        saw_speech |= speech;
        saw_silence |= !speech;
        bool shifted_speech =
            model_->IsSpeech(samples.data(), samples.size(), &shifted);

        ASSERT_EQ(shifted_speech, speech);
        ASSERT_NO_FATAL_FAILURE(CompareModelStates(baseline, shifted, offset));
      }

      EXPECT_TRUE(saw_speech);
      if (phase == 1) {
        EXPECT_TRUE(saw_silence);
        EXPECT_FALSE(baseline.triggered);
        EXPECT_FALSE(speech);
      } else {
        EXPECT_TRUE(baseline.triggered);
      }
    }

    EXPECT_GT(shifted.current_sample, std::numeric_limits<int32_t>::max());
  }

  void CompareSegments(VoiceActivityDetector *vad, const OnlineStream *baseline,
                       const OnlineStream *shifted, int64_t offset,
                       int32_t *num_segments) {
    while (!vad->Empty(baseline)) {
      ASSERT_FALSE(vad->Empty(shifted));
      const auto &a = vad->Front(baseline);
      const auto &b = vad->Front(shifted);

      EXPECT_EQ(b.start, a.start + offset);
      EXPECT_EQ(b.samples, a.samples);
      EXPECT_FALSE(a.samples.empty());

      vad->Pop(baseline);
      vad->Pop(shifted);
      ++*num_segments;
    }

    EXPECT_TRUE(vad->Empty(shifted));
  }

  void CheckDetector(int64_t offset, int32_t input_sample_rate) {
    VoiceActivityDetector vad(config_);
    auto baseline = vad.CreateStream();
    auto shifted = vad.CreateStream();
    auto *a = baseline->GetVadStreamState();
    auto *b = shifted->GetVadStreamState();

    VadStreamStateTestPeer::SetPosition(a, 2 * sample_rate_);
    VadStreamStateTestPeer::SetPosition(b, 2 * sample_rate_ + offset);

    // Exercise arbitrary chunks and the stream's resampler as well.
    float chunk_duration_seconds = 0.1f;
    int32_t chunk_size = input_sample_rate * chunk_duration_seconds;
    std::vector<float> samples(chunk_size, 0.05f);
    int32_t num_segments = 0;

    for (float threshold : {-1.0f, 2.0f, -1.0f}) {
      VadStreamStateTestPeer::SetThreshold(a, threshold);
      VadStreamStateTestPeer::SetThreshold(b, threshold);

      for (int32_t i = 0; i != 10; ++i) {
        baseline->AcceptWaveform(input_sample_rate, samples.data(), chunk_size);
        shifted->AcceptWaveform(input_sample_rate, samples.data(), chunk_size);

        while (vad.IsReady(baseline.get())) {
          ASSERT_TRUE(vad.IsReady(shifted.get()));
          vad.Process(baseline.get());
          vad.Process(shifted.get());
        }

        EXPECT_FALSE(vad.IsReady(shifted.get()));
        EXPECT_EQ(vad.IsSpeechDetected(baseline.get()),
                  vad.IsSpeechDetected(shifted.get()));
        CompareModelStates(VadStreamStateTestPeer::ModelState(*a),
                           VadStreamStateTestPeer::ModelState(*b), offset);

        if (vad.IsSpeechDetected(baseline.get())) {
          auto current_a = vad.CurrentSpeechSegment(baseline.get());
          auto current_b = vad.CurrentSpeechSegment(shifted.get());
          EXPECT_EQ(current_b.start, current_a.start + offset);
          EXPECT_EQ(current_b.samples, current_a.samples);
        }

        ASSERT_NO_FATAL_FAILURE(CompareSegments(
            &vad, baseline.get(), shifted.get(), offset, &num_segments));
        EXPECT_LT(VadStreamStateTestPeer::BufferedSamples(*b),
                  2 * (1 << 16) + model_->WindowSize());
      }
    }

    vad.Flush(baseline.get());
    vad.Flush(shifted.get());
    ASSERT_NO_FATAL_FAILURE(CompareSegments(&vad, baseline.get(), shifted.get(),
                                            offset, &num_segments));
    EXPECT_GT(num_segments, 0);
    EXPECT_GT(VadStreamStateTestPeer::ModelState(*b).current_sample,
              std::numeric_limits<int32_t>::max());

    vad.Reset(baseline.get());
    vad.Reset(shifted.get());
    EXPECT_TRUE(vad.Empty(shifted.get()));
    EXPECT_FALSE(vad.IsSpeechDetected(shifted.get()));
    EXPECT_EQ(VadStreamStateTestPeer::ModelState(*b).current_sample, 0);
    EXPECT_TRUE(VadStreamStateTestPeer::ModelState(*b).states.empty());

    for (int32_t i = 0; i != 10; ++i) {
      baseline->AcceptWaveform(input_sample_rate, samples.data(), chunk_size);
      shifted->AcceptWaveform(input_sample_rate, samples.data(), chunk_size);
      while (vad.IsReady(baseline.get())) {
        ASSERT_TRUE(vad.IsReady(shifted.get()));
        vad.Process(baseline.get());
        vad.Process(shifted.get());
      }
    }

    vad.Flush(baseline.get());
    vad.Flush(shifted.get());
    num_segments = 0;
    ASSERT_NO_FATAL_FAILURE(
        CompareSegments(&vad, baseline.get(), shifted.get(), 0, &num_segments));
  }

  VadModelConfig config_;
  std::unique_ptr<VadModel> model_;
  int32_t sample_rate_ = 0;
};

TEST_P(VadLongRunningTest, ModelNearInt32Overflow) {
  CheckModel(NearInt32Overflow());
}

TEST_P(VadLongRunningTest, ModelAfterTenDays) { CheckModel(AfterDays(10)); }

TEST_P(VadLongRunningTest, ModelAfterHundredDays) {
  CheckModel(AfterDays(100));
}

TEST_P(VadLongRunningTest, DetectorNearInt32Overflow) {
  CheckDetector(NearInt32Overflow(), sample_rate_);
}

TEST_P(VadLongRunningTest, DetectorAfterTenDays) {
  CheckDetector(AfterDays(10), 48000);
}

TEST_P(VadLongRunningTest, DetectorAfterHundredDays) {
  CheckDetector(AfterDays(100), 44100);
}

INSTANTIATE_TEST_SUITE_P(
    Models, VadLongRunningTest,
    ::testing::Values(
        ModelFile{"SileroV4", "silero", "/tmp/silero_vad.onnx"},
        ModelFile{"SileroV5", "silero", "/tmp/silero_vad_v5.onnx"},
        ModelFile{"Ten", "ten", "/tmp/ten-vad.onnx"},
        ModelFile{"TenInt8", "ten", "/tmp/ten-vad.int8.onnx"},
        ModelFile{"FireRed", "fire_red", "/tmp/fire_red_vad.onnx"},
        ModelFile{"FireRedInt8", "fire_red", "/tmp/fire_red_vad.int8.onnx"}),
    [](const ::testing::TestParamInfo<ModelFile> &info) {
      return info.param.name;
    });

TEST(SileroVadModelTest, RejectWindowSizeNotSupportedByModel) {
  VadModelConfig config;
  config.silero_vad.model = "/tmp/silero_vad.onnx";
  if (!FileExists(config.silero_vad.model)) {
    GTEST_SKIP() << "Optional VAD model not found: " << config.silero_vad.model;
  }

  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";

  for (int32_t window_size : {256, 1024}) {
    config.silero_vad.window_size = window_size;
    EXPECT_EXIT(VadModel::Create(config), ::testing::ExitedWithCode(255),
                "window_size must be 512");
  }

  config.silero_vad.window_size = 512;
  EXPECT_NE(VadModel::Create(config), nullptr);
}

}  // namespace

}  // namespace sherpa_onnx
