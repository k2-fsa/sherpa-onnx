// cxx-api-examples/cohere-transcribe-cxx-api.cc
//
// Copyright (c)  2026  Xiaomi Corporation
//
// This file demonstrates how to use the Cohere Transcribe v2 Nano model with
// sherpa-onnx's C++ API wrapper.
//
// v2 accepts an explicit language such as "en" or "zh", or "auto" for
// automatic language detection. v1 requires an explicit language.
// v2 supports the per-stream transcript_mode option: "verbatim" (the
// default) or "clean". v1 has no transcript mode. The v2 prompt always
// enables punctuation and does not support use_punct or use_itn options.
// More details are available at:
// https://k2-fsa.github.io/sherpa/onnx/cohere_transcribe/index.html
//
// clang-format off
//
// wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2
// tar xvf sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2
// rm sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2
//
// clang-format on

#include <chrono>  // NOLINT
#include <cstdio>
#include <iostream>
#include <string>

#include "sherpa-onnx/c-api/cxx-api.h"

int32_t main() {
  using namespace sherpa_onnx::cxx;  // NOLINT
  OfflineRecognizerConfig config;

  config.model_config.cohere_transcribe.encoder =
      "./sherpa-onnx-cohere-transcribe-2.0-nano-int8/cohere-encoder.int8.onnx";
  config.model_config.cohere_transcribe.decoder =
      "./sherpa-onnx-cohere-transcribe-2.0-nano-int8/cohere-decoder.int8.onnx";
  config.model_config.tokens =
      "./sherpa-onnx-cohere-transcribe-2.0-nano-int8/tokens.txt";

  config.model_config.num_threads = 1;
  config.model_config.provider = "cpu";

  std::cout << "Loading model\n";
  OfflineRecognizer recognizer = OfflineRecognizer::Create(config);
  if (!recognizer.Get()) {
    std::cerr << "Please check your config\n";
    return -1;
  }
  std::cout << "Loading model done\n";

  std::string wave_filename =
      "./sherpa-onnx-cohere-transcribe-2.0-nano-int8/test_wavs/en_us-1671__row_000110.wav";
  Wave wave = ReadWave(wave_filename);
  if (wave.samples.empty()) {
    std::cerr << "Failed to read: '" << wave_filename << "'\n";
    return -1;
  }

  std::cout << "Start recognition\n";
  const auto begin = std::chrono::steady_clock::now();

  OfflineStream stream = recognizer.CreateStream();
  stream.SetOption("language", "en");
  // For v2, use "auto" instead of "en" to detect the spoken language:
  // stream.SetOption("language", "auto");
  // v1 requires an explicit language code such as "en" or "zh".
  // For v2, uncomment the following line to remove fillers and repetitions.
  // The default transcript mode is "verbatim".
  // stream.SetOption("transcript_mode", "clean");
  stream.AcceptWaveform(wave.sample_rate, wave.samples.data(),
                        wave.samples.size());

  recognizer.Decode(&stream);

  OfflineRecognizerResult result = recognizer.GetResult(&stream);

  const auto end = std::chrono::steady_clock::now();
  const float elapsed_seconds =
      std::chrono::duration_cast<std::chrono::milliseconds>(end - begin)
          .count() /
      1000.;
  float duration = wave.samples.size() / static_cast<float>(wave.sample_rate);
  float rtf = elapsed_seconds / duration;

  std::cout << "text: " << result.text << "\n";
  printf("Number of threads: %d\n", config.model_config.num_threads);
  printf("Duration: %.3fs\n", duration);
  printf("Elapsed seconds: %.3fs\n", elapsed_seconds);
  printf("(Real time factor) RTF = %.3f / %.3f = %.3f\n", elapsed_seconds,
         duration, rtf);

  return 0;
}
