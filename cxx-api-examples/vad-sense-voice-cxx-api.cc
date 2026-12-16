// cxx-api-examples/vad-sense-voice-cxx-api.cc
//
// Copyright (c)  2026  Xiaomi Corporation

//
// This file demonstrates how to use VAD + SenseVoice with sherpa-onnx's C++
// API.
// clang-format off
//
// To use silero-vad:
//  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
//
// To use ten-vad:
//  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx
//
// To use FireRed VAD:
//  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx
//
// wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/lei-jun-test.wav
//
// wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
// tar xvf sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
// rm sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
//
// clang-format on

#include <algorithm>
#include <cstdio>
#include <iostream>
#include <string>

#include "sherpa-onnx/c-api/cxx-api.h"

int32_t main() {
  using namespace sherpa_onnx::cxx;  // NOLINT
  OfflineRecognizerConfig config;
  // clang-format off
  config.model_config.sense_voice.model =
      "./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/model.int8.onnx";  // NOLINT
  config.model_config.sense_voice.use_itn = true;
  config.model_config.sense_voice.language = "auto";
  config.model_config.tokens =
      "./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/tokens.txt";

  config.model_config.num_threads = 1;

  // clang-format on
  OfflineRecognizer recognizer = OfflineRecognizer::Create(config);
  if (!recognizer.Get()) {
    std::cerr << "Please check your recognizer config\n";
    return -1;
  }

  std::string vad_filename;
  bool use_silero_vad = false;
  bool use_ten_vad = false;
  bool use_fire_red_vad = false;

  if (FileExists("./silero_vad.onnx")) {
    printf("Use silero-vad\n");

    vad_filename = "./silero_vad.onnx";
    use_silero_vad = true;

  } else if (FileExists("./ten-vad.onnx")) {
    printf("Use ten-vad\n");

    vad_filename = "./ten-vad.onnx";
    use_ten_vad = true;
  } else if (FileExists("./fire_red_vad.onnx")) {
    printf("Use FireRed VAD\n");
    vad_filename = "./fire_red_vad.onnx";
    use_fire_red_vad = true;
  } else {
    fprintf(
        stderr,
        "Please provide silero_vad.onnx, ten-vad.onnx, or fire_red_vad.onnx\n");
    return -1;
  }

  VadModelConfig vad_config;
  if (use_silero_vad) {
    vad_config.silero_vad.model = vad_filename;
    vad_config.silero_vad.threshold = 0.25;
    vad_config.silero_vad.min_silence_duration = 0.5;
    vad_config.silero_vad.min_speech_duration = 0.5;
    vad_config.silero_vad.max_speech_duration = 10;
    vad_config.silero_vad.window_size = 512;
  } else if (use_ten_vad) {
    vad_config.ten_vad.model = vad_filename;
    vad_config.ten_vad.threshold = 0.25;
    vad_config.ten_vad.min_silence_duration = 0.5;
    vad_config.ten_vad.min_speech_duration = 0.5;
    vad_config.ten_vad.max_speech_duration = 10;
    vad_config.ten_vad.window_size = 256;
  } else if (use_fire_red_vad) {
    vad_config.fire_red_vad.model = vad_filename;
    vad_config.fire_red_vad.threshold = 0.5;
    vad_config.fire_red_vad.min_silence_duration = 0.25;
    vad_config.fire_red_vad.min_speech_duration = 0.25;
    vad_config.fire_red_vad.max_speech_duration = 20;
  }

  vad_config.debug = true;

  VoiceActivityDetector vad = VoiceActivityDetector::Create(vad_config, 30);
  if (!vad.Get()) {
    std::cerr << "Failed to create VAD. Please check your config\n";
    return -1;
  }

  const std::string wave_filename = "./lei-jun-test.wav";
  Wave wave = ReadWave(wave_filename);
  if (wave.samples.empty()) {
    std::cerr << "Failed to read: '" << wave_filename << "'\n";
    return -1;
  }
  auto vad_stream = vad.CreateStream();
  if (!vad_stream.Get()) {
    std::cerr << "Failed to create VAD stream\n";
    return -1;
  }
  const int32_t vad_sample_rate = vad.SampleRate();
  // The stream accepts arbitrary chunks; here, feed 0.1-second chunks.
  // VAD resamples internally.
  const float chunk_duration_seconds = 0.1f;  // Change to 0.2f for 200 ms.
  int32_t chunk_size = wave.sample_rate * chunk_duration_seconds > 0
                           ? wave.sample_rate * chunk_duration_seconds
                           : 1;
  size_t i = 0;
  bool is_eof = false;
  while (!is_eof) {
    if (i < wave.samples.size()) {
      int32_t n = std::min<size_t>(chunk_size, wave.samples.size() - i);
      vad_stream.AcceptWaveform(wave.sample_rate, wave.samples.data() + i, n);
      i += n;
    } else {
      // Finish input, process remaining windows, and finalize ongoing speech.
      vad.Flush(&vad_stream);
      is_eof = true;
    }

    // Flush can queue segments even when no model window is ready.
    while (vad.IsReady(&vad_stream) || !vad.IsEmpty(&vad_stream)) {
      if (vad.IsReady(&vad_stream)) {
        vad.Process(&vad_stream);
      }
      while (!vad.IsEmpty(&vad_stream)) {
        auto segment = vad.Front(&vad_stream);
        vad.Pop(&vad_stream);
        OfflineStream stream = recognizer.CreateStream();
        // Segment samples and timestamps use the VAD model rate.
        stream.AcceptWaveform(vad_sample_rate, segment.samples.data(),
                              segment.samples.size());
        recognizer.Decode(&stream);
        auto result = recognizer.GetResult(&stream);
        double start = segment.start / static_cast<double>(vad_sample_rate);
        double stop = start + segment.samples.size() /
                                  static_cast<double>(vad_sample_rate);
        printf("%.3f -- %.3f: %s\n", start, stop, result.text.c_str());
      }
    }
  }
  return 0;
}
