// sherpa-onnx/csrc/vad-stream-isolation-test.cc
//
// Copyright (c)  2026  sherpa-onnx contributors
//
// This test feeds two interleaved streams to one Silero VAD instance.
// It checks that flushing or resetting stream A leaves stream B's current
// and queued speech intact. For both streams, it compares segment start
// offsets and samples with the results from separate detectors.
//
// From the repository root on Linux or macOS, build the test and put both
// files in its CTest working directory. The test skips if either is missing.
// clang-format off
/*
  cmake -S . -B build -DSHERPA_ONNX_ENABLE_TESTS=ON
  cmake --build build --target vad-stream-isolation-test
  curl -fSL -o build/sherpa-onnx/csrc/silero_vad.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
  curl -fSL -o build/sherpa-onnx/csrc/lei-jun-test.wav https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/lei-jun-test.wav
  ctest --test-dir build -V -R '^vad-stream-isolation-test$'
*/
// clang-format on

#include <algorithm>
#include <cstdint>
#include <vector>

#include "gtest/gtest.h"
#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/online-stream.h"
#include "sherpa-onnx/csrc/voice-activity-detector.h"
#include "sherpa-onnx/csrc/wave-reader.h"

namespace sherpa_onnx {
namespace {

using Segments = std::vector<SpeechSegment>;

constexpr int32_t kSampleRate = 16000;
constexpr int32_t kCheckpoint = 100;

struct Clip {
  int32_t offset = 0;  // First sample in lei-jun-test.wav.

  int32_t size = 0;  // Total samples to feed.

  int32_t chunk = 0;  // Samples per call, except for the last partial chunk.
};

// The offsets and chunk sizes were chosen empirically for this recording.
// At 28 s and 141 s we start just before speech near 29 s and 142 s.
// After 100 chunks of 661 and 1361 samples respectively, A is in its first
// utterance and B has both active and queued speech. The inputs extend 52
// and 420 samples past a 512-sample window boundary at that point.
constexpr int32_t kChunkA = 661;
constexpr int32_t kSizeA = kCheckpoint * kChunkA;
constexpr Clip kA{28 * kSampleRate, kSizeA, kChunkA};

// B's 20 s cover the checkpoint and the replay of A. The extra 113 samples
// leave a partial model window. The final input chunk has 278 samples.
constexpr Clip kB{141 * kSampleRate, 20 * kSampleRate + 113, 1361};
static_assert(kB.size >= 2 * kCheckpoint * kB.chunk,
              "B must be long enough to interleave a full replay of A");

void Feed(const VoiceActivityDetector &vad, const OnlineStream *stream,
          const std::vector<float> &samples, Clip clip, int32_t index) {
  int32_t pos = index * clip.chunk;
  int32_t n = std::min(clip.chunk, clip.size - pos);
  stream->AcceptWaveform(kSampleRate, samples.data() + clip.offset + pos, n);
  while (vad.IsReady(stream)) {
    vad.Process(stream);
  }
}

Segments Drain(VoiceActivityDetector *vad, const OnlineStream *stream) {
  Segments segments;
  while (!vad->Empty(stream)) {
    segments.push_back(vad->Front(stream));
    vad->Pop(stream);
  }
  return segments;
}

struct Snapshot {
  // Speech still in progress on B at the checkpoint.
  SpeechSegment current;

  // First completed segment waiting in B's queue.
  SpeechSegment front;
};

void CaptureB(const VoiceActivityDetector &vad, const OnlineStream *b,
              Snapshot *state) {
  ASSERT_TRUE(vad.IsSpeechDetected(b));
  ASSERT_FALSE(vad.Empty(b));
  state->current = vad.CurrentSpeechSegment(b);
  state->front = vad.Front(b);
  ASSERT_FALSE(state->current.samples.empty());
  ASSERT_FALSE(state->front.samples.empty());
}

void CheckSegment(const SpeechSegment &expected, const SpeechSegment &actual) {
  ASSERT_FALSE(expected.samples.empty());
  EXPECT_EQ(actual.start, expected.start);
  EXPECT_EQ(actual.samples, expected.samples);
}

void CheckSegments(const Segments &expected, const Segments &actual) {
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    SCOPED_TRACE(i);
    CheckSegment(expected[i], actual[i]);
  }
}

class VadStreamIsolationTest : public ::testing::Test {
 protected:
  void SetUp() override {
    config_.silero_vad.model = "silero_vad.onnx";
    config_.silero_vad.threshold = 0.3f;
    if (!FileExists(config_.silero_vad.model) ||
        !FileExists("lei-jun-test.wav")) {
      GTEST_SKIP() << "Download silero_vad.onnx and lei-jun-test.wav";
    }
    int32_t sample_rate = 0;
    bool ok = false;
    samples_ = ReadWave("lei-jun-test.wav", &sample_rate, &ok);
    ASSERT_TRUE(ok);
    ASSERT_EQ(sample_rate, kSampleRate);
    ASSERT_GE(samples_.size(), kA.offset + kA.size);
    ASSERT_GE(samples_.size(), kB.offset + kB.size);
    ASSERT_NO_FATAL_FAILURE(RunAlone(kA, &expected_a_, nullptr));
    ASSERT_NO_FATAL_FAILURE(RunAlone(kB, &expected_b_, &checkpoint_));
  }

  void RunAlone(Clip clip, Segments *expected, Snapshot *checkpoint) {
    VoiceActivityDetector vad(config_, 20);
    ASSERT_EQ(vad.SampleRate(), kSampleRate);
    auto stream = vad.CreateStream();
    ASSERT_NE(stream, nullptr);
    for (int32_t i = 0; i * clip.chunk < clip.size; ++i) {
      Feed(vad, stream.get(), samples_, clip, i);
      if (checkpoint && i + 1 == kCheckpoint) {
        ASSERT_NO_FATAL_FAILURE(CaptureB(vad, stream.get(), checkpoint));
      }
    }
    vad.Flush(stream.get());
    *expected = Drain(&vad, stream.get());
    ASSERT_FALSE(expected->empty());
  }

  void CheckStreamB(const VoiceActivityDetector &vad, const OnlineStream *b) {
    Snapshot actual;
    ASSERT_NO_FATAL_FAILURE(CaptureB(vad, b, &actual));
    CheckSegment(checkpoint_.current, actual.current);
    CheckSegment(checkpoint_.front, actual.front);
  }

  void RunShared(bool reset) {
    VoiceActivityDetector vad(config_, 20);
    ASSERT_EQ(vad.SampleRate(), kSampleRate);
    auto a = vad.CreateStream();
    auto b = vad.CreateStream();
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);

    for (int32_t i = 0; i < kCheckpoint; ++i) {
      Feed(vad, a.get(), samples_, kA, i);
      Feed(vad, b.get(), samples_, kB, i);
    }

    ASSERT_TRUE(vad.IsSpeechDetected(a.get()));
    ASSERT_TRUE(vad.Empty(a.get()));
    ASSERT_NO_FATAL_FAILURE(CheckStreamB(vad, b.get()));
    if (reset) {
      vad.Reset(a.get());
    } else {
      vad.Flush(a.get());
    }
    ASSERT_NO_FATAL_FAILURE(CheckStreamB(vad, b.get()));
    EXPECT_FALSE(vad.IsSpeechDetected(a.get()));
    EXPECT_TRUE(vad.CurrentSpeechSegment(a.get()).samples.empty());
    EXPECT_EQ(vad.Empty(a.get()), reset);

    // Replay A on the reset stream while B continues from its checkpoint.
    for (int32_t i = kCheckpoint; i * kB.chunk < kB.size; ++i) {
      if (reset && i < 2 * kCheckpoint) {
        Feed(vad, a.get(), samples_, kA, i - kCheckpoint);
      }
      Feed(vad, b.get(), samples_, kB, i);
    }
    if (reset) {
      vad.Flush(a.get());
    }
    CheckSegments(expected_a_, Drain(&vad, a.get()));
    vad.Flush(b.get());
    CheckSegments(expected_b_, Drain(&vad, b.get()));
  }

  VadModelConfig config_;
  std::vector<float> samples_;
  Segments expected_a_;
  Segments expected_b_;
  Snapshot checkpoint_;
};

TEST_F(VadStreamIsolationTest, FlushAWhileBIsActive) { RunShared(false); }

TEST_F(VadStreamIsolationTest, ResetAWhileBIsActive) { RunShared(true); }

}  // namespace
}  // namespace sherpa_onnx
