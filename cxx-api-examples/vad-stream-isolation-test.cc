// cxx-api-examples/vad-stream-isolation-test.cc
//
// Copyright (c)  2026  sherpa-onnx contributors
//
// This test feeds two interleaved streams to one Silero VAD instance.
// It checks that flushing or resetting stream A leaves stream B's current
// and queued speech intact. For both streams, it compares segment start
// offsets and samples with the results from separate detectors.
//
// On Linux, install the sherpa-onnx shared libraries and headers under
// ./build/install as in .github/workflows/cxx-api-platform.yaml.
// Run the following commands from the repository root.
/*
  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/lei-jun-test.wav

  g++ -std=c++17 -o vad-stream-isolation-test \
    ./cxx-api-examples/vad-stream-isolation-test.cc \
    -I ./build/install/include -L ./build/install/lib \
    -lsherpa-onnx-cxx-api -lsherpa-onnx-c-api -lonnxruntime

  export LD_LIBRARY_PATH="$PWD/build/install/lib:$LD_LIBRARY_PATH"
  ./vad-stream-isolation-test
*/

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "sherpa-onnx/c-api/cxx-api.h"

namespace {

using sherpa_onnx::cxx::OnlineStream;
using sherpa_onnx::cxx::SpeechSegment;
using sherpa_onnx::cxx::VadModelConfig;
using sherpa_onnx::cxx::VoiceActivityDetector;
using sherpa_onnx::cxx::Wave;
using Segments = std::vector<SpeechSegment>;

// Different excerpts of lei-jun-test.wav, in samples at 16 kHz. After 100
// chunks both streams have active speech and B also has queued speech.
// A ends between model windows. B continues past the operation on A.
constexpr int32_t kCheckpoint = 100;

struct Clip {
  int32_t offset = 0;

  int32_t size = 0;

  int32_t chunk = 0;
};

constexpr Clip kA{28 * 16000, kCheckpoint * 661, 661};
constexpr Clip kB{141 * 16000, 320113, 1361};
static_assert(kB.size >= 2 * kCheckpoint * kB.chunk,
              "B must be long enough to interleave a full replay of A");

void Require(bool ok, const std::string &message) {
  if (!ok) {
    throw std::runtime_error(message);
  }
}

VoiceActivityDetector CreateDetector() {
  VadModelConfig config;
  config.silero_vad.model = "./silero_vad.onnx";
  config.silero_vad.threshold = 0.3f;
  auto vad = VoiceActivityDetector::Create(config, 20);
  Require(vad.Get() && vad.SampleRate() == 16000, "Expected a 16 kHz detector");
  return vad;
}

void Feed(const VoiceActivityDetector &vad, const OnlineStream &stream,
          const Wave &wave, Clip clip, int32_t index) {
  int32_t pos = index * clip.chunk;
  int32_t n = std::min(clip.chunk, clip.size - pos);
  stream.AcceptWaveform(wave.sample_rate,
                        wave.samples.data() + clip.offset + pos, n);
  while (vad.IsReady(&stream)) {
    vad.Process(&stream);
  }
}

Segments Drain(const VoiceActivityDetector &vad, const OnlineStream &stream) {
  Segments segments;
  while (!vad.IsEmpty(&stream)) {
    segments.push_back(vad.Front(&stream));
    vad.Pop(&stream);
  }
  Require(!segments.empty(), "Expected at least one completed segment");
  return segments;
}

struct Snapshot {
  SpeechSegment current;

  SpeechSegment front;
};

Snapshot CaptureB(const VoiceActivityDetector &vad, const OnlineStream &b) {
  Require(vad.IsDetected(&b), "B lost active speech");
  Require(!vad.IsEmpty(&b), "B lost queued speech");
  Snapshot state{vad.CurrentSegment(&b), vad.Front(&b)};
  Require(!state.current.samples.empty() && !state.front.samples.empty(),
          "Expected non-empty current and queued segments on B");
  return state;
}

Segments RunAlone(const Wave &wave, Clip clip, Snapshot *checkpoint) {
  auto vad = CreateDetector();
  auto stream = vad.CreateStream();
  Require(stream.Get(), "Failed to create standalone stream");
  for (int32_t i = 0; i * clip.chunk < clip.size; ++i) {
    Feed(vad, stream, wave, clip, i);
    if (checkpoint && i + 1 == kCheckpoint) {
      *checkpoint = CaptureB(vad, stream);
    }
  }
  vad.Flush(&stream);
  return Drain(vad, stream);
}

bool SameSegment(const SpeechSegment &a, const SpeechSegment &b) {
  return a.start == b.start && !a.samples.empty() && a.samples == b.samples;
}

void CheckStreamB(const Snapshot &expected, const Snapshot &actual) {
  Require(SameSegment(expected.current, actual.current),
          "B current segment changed");
  Require(SameSegment(expected.front, actual.front), "B queue front changed");
}

void CheckSegments(const std::string &name, const Segments &expected,
                   const Segments &actual) {
  Require(expected.size() == actual.size(), name + " segment count changed");
  for (size_t i = 0; i < expected.size(); ++i) {
    Require(SameSegment(expected[i], actual[i]),
            name + " differs at segment " + std::to_string(i));
  }
}

void RunShared(const Wave &wave, const Segments &expected_a,
               const Segments &expected_b, const Snapshot &checkpoint,
               bool reset) {
  auto vad = CreateDetector();
  auto a = vad.CreateStream();
  auto b = vad.CreateStream();
  Require(a.Get() && b.Get(), "Failed to create shared streams");

  for (int32_t i = 0; i < kCheckpoint; ++i) {
    Feed(vad, a, wave, kA, i);
    Feed(vad, b, wave, kB, i);
  }

  Require(vad.IsDetected(&a) && vad.IsEmpty(&a), "Expected open speech on A");
  CheckStreamB(checkpoint, CaptureB(vad, b));
  if (reset) {
    vad.Reset(&a);
  } else {
    vad.Flush(&a);
  }
  CheckStreamB(checkpoint, CaptureB(vad, b));
  Require(!vad.IsDetected(&a) && vad.CurrentSegment(&a).samples.empty() &&
              vad.IsEmpty(&a) == reset,
          "Unexpected A state after the operation");

  // Replay A on the reset stream while B continues from its checkpoint.
  for (int32_t i = kCheckpoint; i * kB.chunk < kB.size; ++i) {
    if (reset && i < 2 * kCheckpoint) {
      Feed(vad, a, wave, kA, i - kCheckpoint);
    }
    Feed(vad, b, wave, kB, i);
  }
  if (reset) {
    vad.Flush(&a);
  }
  CheckSegments("A", expected_a, Drain(vad, a));
  vad.Flush(&b);
  CheckSegments("B", expected_b, Drain(vad, b));
}

}  // namespace

static int32_t Run() noexcept {  // NOLINT(bugprone-exception-escape)
  try {
    auto wave = sherpa_onnx::cxx::ReadWave("./lei-jun-test.wav");
    Require(
        wave.sample_rate == 16000 && wave.samples.size() >= kB.offset + kB.size,
        "Expected the 16 kHz 'lei-jun-test.wav' fixture");
    Snapshot checkpoint;
    auto a = RunAlone(wave, kA, nullptr);
    auto b = RunAlone(wave, kB, &checkpoint);
    for (bool reset : {false, true}) {
      std::cout << (reset ? "Reset" : "Flush") << " A with B active\n";
      RunShared(wave, a, b, checkpoint, reset);
      std::cout << "Matched " << a.size() << " A and " << b.size()
                << " B segments against standalone detectors\n";
    }
  } catch (const std::exception &e) {
    std::cerr << "VAD stream isolation failed: " << e.what() << '\n';
    return 1;
  } catch (...) {
    std::cerr << "Unexpected error during VAD stream isolation test\n";
    return 1;
  }
  return 0;
}

int32_t main() { return Run(); }  // NOLINT(bugprone-exception-escape)
