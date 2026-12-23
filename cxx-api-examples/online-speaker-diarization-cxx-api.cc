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
#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "sherpa-onnx/c-api/cxx-api.h"

int main(int argc, char **argv) {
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

  const std::string wav_filename =
      argc > 1 ? argv[1] : "./0-four-speakers-zh.wav";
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

  std::array<double, 8> active_start;
  active_start.fill(-1.0);
  std::array<std::vector<std::pair<double, double>>, 8> turns;
  int64_t next_frame = 0;
  float frame_shift = 0;
  auto drain = [&]() {
    while (diarizer.IsReady(&stream)) {
      diarizer.DecodeStream(&stream);
      OnlineSpeakerDiarizationResult result = diarizer.GetResult(&stream);
      if (result.num_speaker_slots != 8 ||
          result.speaker_activity.size() !=
              static_cast<size_t>(result.num_frames) ||
          result.start_frame != next_frame || result.frame_shift <= 0) {
        throw std::runtime_error("Invalid online diarization result");
      }
      if (frame_shift == 0) {
        frame_shift = result.frame_shift;
      } else if (frame_shift != result.frame_shift) {
        throw std::runtime_error("Diarization frame shift changed");
      }
      for (int32_t i = 0; i < result.num_frames; ++i) {
        const uint8_t mask = result.speaker_activity[i];
        const double frame_start = (result.start_frame + i) * frame_shift;
        for (int32_t speaker = 0; speaker < 8; ++speaker) {
          const bool active = (mask & (1u << speaker)) != 0;
          if (active && active_start[speaker] < 0) {
            active_start[speaker] = frame_start;
          } else if (!active && active_start[speaker] >= 0) {
            turns[speaker].emplace_back(active_start[speaker], frame_start);
            active_start[speaker] = -1;
          }
        }
      }
      next_frame += result.num_frames;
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
  const double audio_duration =
      static_cast<double>(wave.samples.size()) / wave.sample_rate;
  const double final_time = next_frame * frame_shift;
  for (int32_t speaker = 0; speaker < 8; ++speaker) {
    if (active_start[speaker] >= 0) {
      turns[speaker].emplace_back(active_start[speaker], final_time);
    }
  }
  const double elapsed = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - start_time)
                             .count();
  int32_t num_turns = 0;
  std::cout << std::fixed << std::setprecision(3);
  for (int32_t speaker = 0; speaker < 8; ++speaker) {
    for (const auto &turn : turns[speaker]) {
      std::cout << turn.first << " -- " << turn.second << " speaker_"
                << std::setw(2) << std::setfill('0') << speaker << "\n";
      ++num_turns;
    }
  }
  std::cout << "Audio duration: " << audio_duration << " s\n";
  std::cout << "Elapsed seconds: " << elapsed << " s\n";
  std::cout << "Real time factor (RTF): " << elapsed << " / " << audio_duration
            << " = " << elapsed / audio_duration << "\n";
  return num_turns > 0 ? 0 : 1;
}
