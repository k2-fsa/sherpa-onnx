// cxx-api-examples/nomo-pvad-microphone.cc
//
// Copyright (c)  2026  sherpa-onnx contributors
//
// Detect an enrolled speaker in microphone audio using NOMO-PVAD.

#include <algorithm>
#include <chrono>  // NOLINT
#include <cmath>
#include <condition_variable>  // NOLINT
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <mutex>  // NOLINT
#include <string>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/circular-buffer.h"
#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/microphone.h"
#include "sherpa-onnx/csrc/parse-options.h"
#include "sherpa-onnx/csrc/speaker-embedding-extractor.h"
#include "sherpa-onnx/csrc/vad-model.h"
#include "sherpa-onnx/csrc/wave-reader.h"

namespace {

constexpr int32_t kSampleRate = 16000;
volatile std::sig_atomic_t stop = 0;

void Stop(int) { stop = 1; }

// PortAudio supplies variable-size blocks. The consumer reads exactly one
// enrollment clip or one model window at a time.
class MicrophoneInput {
 public:
  MicrophoneInput(sherpa_onnx::Microphone *mic, int32_t block_size)
      : mic_(mic),
        block_size_(block_size),
        capacity_(block_size + kSampleRate),
        buffer_(capacity_) {}

  ~MicrophoneInput() { mic_->CloseDevice(); }

  bool Open(int32_t device) {
    return mic_->OpenDevice(device, kSampleRate, 1, Capture, this);
  }

  std::vector<float> Read(bool *overflowed) {
    std::unique_lock<std::mutex> lock(mutex_);
    while (!stop && !overflowed_ && buffer_.Size() < block_size_) {
      // Also notice Ctrl+C if the device stops delivering callbacks.
      ready_.wait_for(lock, std::chrono::milliseconds(100));
    }
    *overflowed = std::exchange(overflowed_, false);
    if (stop || buffer_.Size() < block_size_) {
      return {};
    }
    auto samples = buffer_.Get(buffer_.Head(), block_size_);
    buffer_.Pop(block_size_);
    return samples;
  }

 private:
  static int Capture(const void *input, void *, unsigned long frames,  // NOLINT
                     const PaStreamCallbackTimeInfo *,
                     PaStreamCallbackFlags flags, void *user_data) {
    auto &self = *static_cast<MicrophoneInput *>(user_data);
    {
      std::lock_guard<std::mutex> lock(self.mutex_);
      if (!input || (flags & (paInputOverflow | paInputUnderflow)) ||
          frames > static_cast<size_t>(self.capacity_ - self.buffer_.Size())) {
        self.buffer_.Reset();
        self.overflowed_ = true;
      }
      if (input) {
        int32_t n = std::min<size_t>(frames, self.capacity_);
        const float *p = static_cast<const float *>(input);
        self.buffer_.Push(p + (frames - n), n);
      }
    }
    self.ready_.notify_one();
    return paContinue;
  }

  sherpa_onnx::Microphone *mic_;
  int32_t block_size_;
  int32_t capacity_;
  sherpa_onnx::CircularBuffer buffer_;
  std::mutex mutex_;
  std::condition_variable ready_;
  bool overflowed_ = false;
};

std::vector<float> RecordEnrollment(sherpa_onnx::Microphone *mic,
                                    int32_t device) {
  fprintf(stderr,
          "Press Enter, then have the target speaker speak alone for "
          "10 seconds.\n");
  std::string line;
  if (!std::getline(std::cin, line)) {
    fprintf(stderr, "Supply --enroll-wav=FILE to enroll from a recording.\n");
    return {};
  }

  MicrophoneInput input(mic, 10 * kSampleRate);
  if (!input.Open(device)) {
    return {};
  }
  fprintf(stderr, "Recording enrollment...\n");
  bool overflowed;
  auto samples = input.Read(&overflowed);
  if (overflowed) {
    fprintf(stderr, "Microphone overflow during enrollment. Please retry.\n");
    return {};
  }
  return samples;
}

std::vector<float> Enroll(
    const sherpa_onnx::SpeakerEmbeddingExtractorConfig &config,
    const std::string &wav, sherpa_onnx::Microphone *mic, int32_t device) {
  sherpa_onnx::SpeakerEmbeddingExtractor extractor(config);
  if (extractor.Dim() != 192) {
    fprintf(stderr, "NOMO-PVAD requires the 192-dimensional ERes2NetV2.\n");
    return {};
  }

  int32_t rate = kSampleRate;
  std::vector<float> samples;
  if (wav.empty()) {
    samples = RecordEnrollment(mic, device);
  } else {
    bool ok = false;
    samples = sherpa_onnx::ReadWave(wav, &rate, &ok);
    if (!ok) {
      return {};
    }
  }
  if (samples.empty()) {
    return {};
  }
  if (std::all_of(samples.begin(), samples.end(),
                  [](float x) { return x == 0; })) {
    fprintf(stderr, "The enrollment is silent. Record the target speaker.\n");
    return {};
  }

  auto stream = extractor.CreateStream();
  stream->AcceptWaveform(rate, samples.data(), samples.size());
  stream->InputFinished();
  if (!extractor.IsReady(stream.get())) {
    fprintf(stderr, "The enrollment recording is too short.\n");
    return {};
  }
  auto embedding = extractor.Compute(stream.get());
  if (std::any_of(embedding.begin(), embedding.end(),
                  [](float x) { return !std::isfinite(x); }) ||
      std::all_of(embedding.begin(), embedding.end(),
                  [](float x) { return x == 0; })) {
    fprintf(stderr, "Could not extract an embedding from the recording.\n");
    return {};
  }
  return embedding;
}

}  // namespace

int main(int argc, char *argv[]) {
  sherpa_onnx::ParseOptions po(R"(
Detect when the enrolled speaker is talking into the microphone.
Run from the directory containing the two ONNX models.

  sherpa-onnx-nomo-pvad-microphone
  sherpa-onnx-nomo-pvad-microphone --enroll-wav=alice.wav
)");
  sherpa_onnx::VadModelConfig config;
  config.nomo_pvad.model = "nomo-pvad.onnx";
  config.num_threads = 2;
  sherpa_onnx::SpeakerEmbeddingExtractorConfig speaker;
  speaker.model = "3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx";
  std::string enroll_wav;
  int32_t device = paNoDevice;
  po.Register("enroll-wav", &enroll_wav, "A WAV of the target speaker alone");
  po.Register("nomo-pvad-model", &config.nomo_pvad.model, "NOMO-PVAD model");
  po.Register("embedding-model", &speaker.model, "ERes2NetV2 speaker model");
  po.Register("threshold", &config.nomo_pvad.threshold, "Detection threshold");
  po.Register("num-threads", &config.num_threads, "CPU inference threads");
  po.Register("device", &device, "Input device ID (-1 uses the default)");
  po.Read(argc, argv);
  if (po.NumArgs() != 0 || config.num_threads < 1 ||
      !(config.nomo_pvad.threshold > 0 && config.nomo_pvad.threshold < 1)) {
    po.PrintUsage();
    return 1;
  }
  speaker.num_threads = config.num_threads;
  if (!speaker.Validate() || !sherpa_onnx::FileExists(config.nomo_pvad.model)) {
    fprintf(stderr, "Check the paths to the two ONNX models.\n");
    return 1;
  }

  sherpa_onnx::Microphone mic;
  if (device == paNoDevice) {
    device = mic.GetDefaultInputDevice();
  }
  mic.PrintDevices(device);
  const PaDeviceInfo *info = Pa_GetDeviceInfo(device);
  if (!info || info->maxInputChannels == 0) {
    fprintf(stderr, "Select a microphone with --device=ID.\n");
    return 1;
  }
  config.nomo_pvad.speaker_embedding =
      Enroll(speaker, enroll_wav, &mic, device);
  if (config.nomo_pvad.speaker_embedding.empty() || !config.Validate()) {
    return 1;
  }

  auto vad = sherpa_onnx::VadModel::Create(config);
  sherpa_onnx::VadModelState state;
  const int32_t chunk_size = vad->WindowSize();
  MicrophoneInput input(&mic, chunk_size);
  if (!input.Open(device)) {
    return 1;
  }
  std::signal(SIGINT, Stop);
  fprintf(stderr, "Listening for the target speaker. Press Ctrl+C to stop.\n");
  int64_t processed = 0;
  bool speaking = false;
  while (!stop) {
    bool overflowed;
    auto samples = input.Read(&overflowed);
    if (overflowed) {
      fprintf(stderr, "Microphone overflow. Restarting detection.\n");
      state = sherpa_onnx::VadModelState{};
    }
    if (samples.empty()) {
      continue;
    }
    const bool detected = vad->IsSpeech(samples.data(), chunk_size, &state);
    processed += chunk_size;
    if (speaking != detected) {
      speaking = detected;
      fprintf(stderr, "[%.2fs] Target speaker %s\n",
              static_cast<double>(processed) / kSampleRate,
              speaking ? "speaking" : "stopped");
    }
  }
  fprintf(stderr, "Stopped.\n");
  return 0;
}
