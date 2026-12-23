// cxx-api-examples/zipformer-transducer-simulate-streaming-microphone-cxx-api.cc
// Copyright (c)  2025  Xiaomi Corporation
//
// This file demonstrates how to use Zipformer transducer with sherpa-onnx's C++
// API for streaming speech recognition from a microphone.
//
// clang-format off
//
// wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
// wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx
// wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx
//
// wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01.tar.bz2
// tar xvf sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01.tar.bz2
// rm sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01.tar.bz2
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
#include <utility>
#include <vector>

#include "portaudio.h"       // NOLINT
#include "sherpa-display.h"  // NOLINT
#include "sherpa-onnx/c-api/cxx-api.h"
#include "sherpa-onnx/csrc/microphone.h"

std::queue<std::vector<float>> samples_queue;
std::condition_variable condition_variable;
std::mutex mutex;
std::atomic<bool> stop{false};

static void Handler(int32_t /*sig*/) {
  // Only async-signal-safe work here: the main loop polls `stop`.
  stop = true;
}

static int32_t RecordCallback(const void *input_buffer,
                              void * /*output_buffer*/,
                              unsigned long frames_per_buffer,  // NOLINT
                              const PaStreamCallbackTimeInfo * /*time_info*/,
                              PaStreamCallbackFlags /*status_flags*/,
                              void * /*user_data*/) {
  std::lock_guard<std::mutex> lock(mutex);
  samples_queue.emplace(
      reinterpret_cast<const float *>(input_buffer),
      reinterpret_cast<const float *>(input_buffer) + frames_per_buffer);
  condition_variable.notify_one();

  return stop ? paComplete : paContinue;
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
  config.model_config.transducer.encoder =
      "./sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/"
      "encoder-epoch-99-avg-1.int8.onnx";

  config.model_config.transducer.decoder =
      "./sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/"
      "decoder-epoch-99-avg-1.onnx";

  config.model_config.transducer.joiner =
      "./sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/"
      "joiner-epoch-99-avg-1.int8.onnx";
  config.model_config.tokens =
      "./sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/tokens.txt";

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

int32_t main() {
  signal(SIGINT, Handler);

  using namespace sherpa_onnx::cxx;  // NOLINT

  auto vad = CreateVad();
  auto vad_stream = vad.CreateStream();
  if (!vad_stream.Get()) {
    std::cerr << "Failed to create VAD stream\n";
    return -1;
  }
  auto recognizer = CreateOfflineRecognizer();

  sherpa_onnx::Microphone mic;

  PaDeviceIndex num_devices = Pa_GetDeviceCount();
  if (num_devices == 0) {
    std::cerr << "  If you are using Linux, please try "
                 "./build/bin/zipformer-ctc-simulate-streaming-alsa-cxx-api\n";
    return -1;
  }

  int32_t device_index = Pa_GetDefaultInputDevice();
  const char *pDeviceIndex = std::getenv("SHERPA_ONNX_MIC_DEVICE");
  if (pDeviceIndex) {
    fprintf(stderr, "Use specified device: %s\n", pDeviceIndex);
    device_index = atoi(pDeviceIndex);
  }
  mic.PrintDevices(device_index);

  float mic_sample_rate = 16000;
  const char *sample_rate_str = std::getenv("SHERPA_ONNX_MIC_SAMPLE_RATE");
  if (sample_rate_str) {
    mic_sample_rate = atof(sample_rate_str);
    fprintf(stderr, "Use sample rate %f for mic\n", mic_sample_rate);
  }
  if (!mic.OpenDevice(device_index, mic_sample_rate, 1, RecordCallback,
                      nullptr)) {
    std::cerr << "Failed to open microphone device\n";
    return -1;
  }

  auto started_time = std::chrono::steady_clock::now();

  SherpaDisplay display;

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
        mic.CloseDevice();
        lock.lock();
        if (samples_queue.empty()) {
          break;
        }
      }
      samples = std::move(samples_queue.front());
      samples_queue.pop();
    }

    // The VAD stream accepts arbitrary chunk sizes and resamples internally.
    vad_stream.AcceptWaveform(mic_sample_rate, samples.data(), samples.size());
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

  return 0;
}
