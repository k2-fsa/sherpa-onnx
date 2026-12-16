// cxx-api-examples/sense-voice-simulate-streaming-alsa-cxx-api.cc
// Copyright (c)  2025  Xiaomi Corporation

//
// This file demonstrates how to use sense voice with sherpa-onnx's C++ API
// for streaming speech recognition from a microphone.
//
// clang-format off
//
// wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
// wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx
// wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx
//
// wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
// tar xvf sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
// rm sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
//
// clang-format on

#include <signal.h>
#include <stdio.h>
#include <stdlib.h>

#include <atomic>
#include <chrono>              // NOLINT
#include <condition_variable>  // NOLINT
#include <iostream>
#include <mutex>  // NOLINT
#include <queue>
#include <string>
#include <thread>  // NOLINT
#include <utility>
#include <vector>

#include "sherpa-display.h"  // NOLINT
#include "sherpa-onnx/c-api/cxx-api.h"
#include "sherpa-onnx/csrc/alsa.h"

std::queue<std::vector<float>> samples_queue;
std::condition_variable condition_variable;
std::mutex mutex;
std::atomic<bool> stop{false};

static void Handler(int32_t /*sig*/) {
  // Only async-signal-safe work here: the main loop polls `stop`.
  stop = true;
}

static void RecordCallback(sherpa_onnx::Alsa *alsa) {
  int32_t chunk = 0.1 * alsa->GetActualSampleRate();
  while (!stop) {
    std::vector<float> samples = alsa->Read(chunk);

    std::lock_guard<std::mutex> lock(mutex);
    samples_queue.emplace(std::move(samples));
    condition_variable.notify_one();
  }
}

static sherpa_onnx::cxx::VoiceActivityDetector CreateVad() {
  using namespace sherpa_onnx::cxx;  // NOLINT
  VadModelConfig config;
  if (FileExists("./silero_vad.onnx")) {
    config.silero_vad.model = "./silero_vad.onnx";
    config.silero_vad.threshold = 0.5;
    config.silero_vad.min_silence_duration = 0.1;
    config.silero_vad.min_speech_duration = 0.25;
    config.silero_vad.max_speech_duration = 8;
  } else if (FileExists("./ten-vad.onnx")) {
    config.ten_vad.model = "./ten-vad.onnx";
    config.ten_vad.threshold = 0.5;
    config.ten_vad.min_silence_duration = 0.1;
    config.ten_vad.min_speech_duration = 0.25;
    config.ten_vad.max_speech_duration = 8;
    config.ten_vad.window_size = 256;
  } else if (FileExists("./fire_red_vad.onnx")) {
    config.fire_red_vad.model = "./fire_red_vad.onnx";
    config.fire_red_vad.threshold = 0.5;
    config.fire_red_vad.min_silence_duration = 0.1;
    config.fire_red_vad.min_speech_duration = 0.25;
    config.fire_red_vad.max_speech_duration = 8;
  } else {
    std::cerr << "Please provide silero_vad.onnx, ten-vad.onnx, or "
                 "fire_red_vad.onnx\n";
    exit(-1);
  }

  config.debug = false;

  VoiceActivityDetector vad = VoiceActivityDetector::Create(config, 20);
  if (!vad.Get()) {
    std::cerr << "Failed to create VAD. Please check your config\n";
    exit(-1);
  }

  return vad;
}

static sherpa_onnx::cxx::OfflineRecognizer CreateOfflineRecognizer() {
  using namespace sherpa_onnx::cxx;  // NOLINT
  OfflineRecognizerConfig config;

  // clang-format off
  config.model_config.sense_voice.model =
      "./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/"
      "model.int8.onnx";
  config.model_config.sense_voice.use_itn = false;
  config.model_config.sense_voice.language = "auto";
  config.model_config.tokens =
      "./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/tokens.txt";

  config.model_config.num_threads = 2;
  config.model_config.debug = false;
  // clang-format on

  std::cout << "Loading model\n";
  OfflineRecognizer recognizer = OfflineRecognizer::Create(config);
  if (!recognizer.Get()) {
    std::cerr << "Please check your config\n";
    exit(-1);
  }
  std::cout << "Loading model done\n";
  return recognizer;
}

static void DrainVadSegments(
    const sherpa_onnx::cxx::VoiceActivityDetector &vad,
    const sherpa_onnx::cxx::OnlineStream *vad_stream,
    const sherpa_onnx::cxx::OfflineRecognizer &recognizer,
    sherpa_onnx::cxx::SherpaDisplay *display) {
  while (!vad.IsEmpty(vad_stream)) {
    auto segment = vad.Front(vad_stream);
    vad.Pop(vad_stream);

    sherpa_onnx::cxx::OfflineStream stream = recognizer.CreateStream();
    stream.AcceptWaveform(vad.SampleRate(), segment.samples.data(),
                          segment.samples.size());
    recognizer.Decode(&stream);
    auto result = recognizer.GetResult(&stream);
    display->UpdateText(result.text);
    display->FinalizeCurrentSentence();
    display->Display();
  }
}

int32_t main(int32_t argc, const char *argv[]) {
  const char *kUsageMessage = R"usage(
Usage:

wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx

wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
tar xvf sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
rm sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2

./sense-voice-simulate-streaming-alsa-cxx-api device_name

The device name specifies which microphone to use in case there are several
on your system. You can use

  arecord -l

to find all available microphones on your computer. For instance, if it outputs

**** List of CAPTURE Hardware Devices ****
card 3: UACDemoV10 [UACDemoV1.0], device 0: USB Audio [USB Audio]
  Subdevices: 1/1
  Subdevice #0: subdevice #0

and if you want to select card 3 and device 0 on that card, please use:

  plughw:3,0

as the device_name.
)usage";

  if (argc != 2) {
    fprintf(stderr, "%s\n", kUsageMessage);
    return -1;
  }

  signal(SIGINT, Handler);

  using namespace sherpa_onnx::cxx;  // NOLINT

  auto vad = CreateVad();
  auto vad_stream = vad.CreateStream();
  if (!vad_stream.Get()) {
    std::cerr << "Failed to create VAD stream\n";
    return -1;
  }
  auto recognizer = CreateOfflineRecognizer();

  int32_t expected_sample_rate = 16000;

  std::string device_name = argv[1];
  sherpa_onnx::Alsa alsa(device_name.c_str());
  fprintf(stderr, "Use recording device: %s\n", device_name.c_str());

  if (alsa.GetExpectedSampleRate() != expected_sample_rate) {
    fprintf(stderr, "sample rate: %d != %d\n", alsa.GetExpectedSampleRate(),
            expected_sample_rate);
    exit(-1);
  }

  auto started_time = std::chrono::steady_clock::now();

  SherpaDisplay display;

  std::thread record_thread(RecordCallback, &alsa);

  std::cout << "Started! Please speak\n";

  while (true) {
    std::vector<float> samples;
    {
      std::unique_lock<std::mutex> lock(mutex);
      while (samples_queue.empty() && !stop) {
        condition_variable.wait_for(lock, std::chrono::milliseconds(100));
      }
      if (stop) {
        lock.unlock();
        if (record_thread.joinable()) {
          record_thread.join();
        }
        lock.lock();
        if (samples_queue.empty()) {
          break;
        }
      }
      samples = std::move(samples_queue.front());
      samples_queue.pop();
    }

    // The VAD stream accepts arbitrary chunk sizes and resamples internally.
    vad_stream.AcceptWaveform(expected_sample_rate, samples.data(),
                              samples.size());
    while (vad.IsReady(&vad_stream)) {
      vad.Process(&vad_stream);
      DrainVadSegments(vad, &vad_stream, recognizer, &display);
    }

    auto current_time = std::chrono::steady_clock::now();
    const float elapsed_seconds =
        std::chrono::duration_cast<std::chrono::milliseconds>(current_time -
                                                              started_time)
            .count() /
        1000.;
    if (vad.IsDetected(&vad_stream) && elapsed_seconds > 0.2) {
      auto segment = vad.CurrentSegment(&vad_stream);
      if (!segment.samples.empty()) {
        OfflineStream stream = recognizer.CreateStream();
        stream.AcceptWaveform(vad.SampleRate(), segment.samples.data(),
                              segment.samples.size());
        recognizer.Decode(&stream);
        auto result = recognizer.GetResult(&stream);
        display.UpdateText(result.text);
        display.Display();
        started_time = std::chrono::steady_clock::now();
      }
    }
  }

  // Finish the resampler tail and recognize speech still active at shutdown.
  vad.Flush(&vad_stream);
  DrainVadSegments(vad, &vad_stream, recognizer, &display);

  if (stop) {
    fprintf(stderr, "\nCaught Ctrl + C. Exiting...\n");
  }

  if (record_thread.joinable()) {
    record_thread.join();
  }

  return 0;
}
