// cxx-api-examples/online-speaker-diarization-cxx-api.cc
//
// Copyright (c)  2026  Xiaomi Corporation

// This file demonstrates streaming Nemotron 3 speaker diarization with the
// C++ API. The same loop works for live packets and packets read from a file.

// clang-format off
//
// wget https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-nemotron-3-diarization-int8-2026-12-21.tar.bz2
// tar xvf sherpa-onnx-nemotron-3-diarization-int8-2026-12-21.tar.bz2
// rm sherpa-onnx-nemotron-3-diarization-int8-2026-12-21.tar.bz2
//
// wget https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/0-four-speakers-zh.wav
//
// clang-format on

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

#include "sherpa-onnx/c-api/cxx-api.h"

int32_t main() {
  using namespace sherpa_onnx::cxx;  // NOLINT

  OnlineSpeakerDiarizationConfig config;
  // clang-format off
  config.model = "./sherpa-onnx-nemotron-3-diarization-int8-2026-12-21/nemotron-3-diarization.int8.onnx";
  // clang-format on
  config.chunk_size_ms = 240;
  config.num_threads = 2;
  config.provider = "cpu";

  OnlineSpeakerDiarization diarizer = OnlineSpeakerDiarization::Create(config);
  if (!diarizer.Get()) {
    std::cerr << "Failed to create online speaker diarization\n";
    return 1;
  }

  const std::string wav_filename = "./0-four-speakers-zh.wav";
  Wave wave = ReadWave(wav_filename);
  if (wave.samples.empty()) {
    std::cerr << "Failed to read " << wav_filename << "\n";
    return 1;
  }
  if (wave.sample_rate != diarizer.GetSampleRate()) {
    std::cerr << "Expected 16 kHz mono audio\n";
    return 1;
  }

  OnlineStream stream = diarizer.CreateStream();
  if (!stream.Get()) {
    std::cerr << "Failed to create an online stream\n";
    return 1;
  }

  int64_t num_frames = 0;
  int64_t active_frames = 0;
  uint8_t active_speakers = 0;
  auto drain = [&]() {
    while (diarizer.IsReady(&stream)) {
      diarizer.DecodeStream(&stream);
      OnlineSpeakerDiarizationResult result = diarizer.GetResult(&stream);
      if (result.num_speaker_slots != 8 ||
          result.speaker_activity.size() !=
              static_cast<size_t>(result.num_frames)) {
        throw std::runtime_error("Invalid online diarization result");
      }
      for (uint8_t mask : result.speaker_activity) {
        ++num_frames;
        if (mask != 0) {
          ++active_frames;
          active_speakers |= mask;
        }
      }
    }
  };

  const int32_t packet_size = diarizer.GetSampleRate() / 50;
  const auto start_time = std::chrono::steady_clock::now();
  for (size_t offset = 0; offset < wave.samples.size(); offset += packet_size) {
    const int32_t count = static_cast<int32_t>(std::min(
        static_cast<size_t>(packet_size), wave.samples.size() - offset));
    stream.AcceptWaveform(diarizer.GetSampleRate(),
                          wave.samples.data() + offset, count);
    drain();
  }

  stream.InputFinished();
  drain();
  const double elapsed = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - start_time)
                             .count();
  const double audio_duration =
      static_cast<double>(wave.samples.size()) / wave.sample_rate;

  std::cout << "frames=" << num_frames << " active_frames=" << active_frames
            << " speaker_mask=0x" << std::hex
            << static_cast<int>(active_speakers) << std::dec << "\n";
  std::cout << "Audio duration: " << audio_duration << " s\n";
  std::cout << "Elapsed seconds: " << elapsed << " s\n";
  std::cout << "Real time factor (RTF): " << elapsed << " / " << audio_duration
            << " = " << elapsed / audio_duration << "\n";
  return num_frames > 0 && active_frames > 0 ? 0 : 1;
}
