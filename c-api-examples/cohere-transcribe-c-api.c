// c-api-examples/cohere-transcribe-c-api.c
//
// Copyright (c)  2026  Xiaomi Corporation

// This example uses Cohere Transcribe v2 Nano with the sherpa-onnx C API.
// v2 accepts an explicit language such as "en" or "zh", or "auto" for
// automatic language detection. Cohere Transcribe v1 requires an explicit
// language code. v2 supports the per-stream transcript_mode option:
// "verbatim" (the default) or "clean"; v1 has no transcript mode.
// The v2 prompt always enables punctuation and has no use_punct or use_itn
// controls. See the full guide at:
// https://k2-fsa.github.io/sherpa/onnx/cohere_transcribe/index.html

// We assume you have pre-downloaded the Cohere Transcribe model
// from https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models
// An example is given below:
//
// clang-format off
//
// wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2
// tar xvf sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2
// rm sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2
//
// clang-format on

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sherpa-onnx/c-api/c-api.h"

int32_t main() {
  // clang-format off
  const char *wav_filename = "./sherpa-onnx-cohere-transcribe-2.0-nano-int8/test_wavs/en_us-1671__row_000110.wav";
  const char *encoder_filename = "sherpa-onnx-cohere-transcribe-2.0-nano-int8/cohere-encoder.int8.onnx";
  const char *decoder_filename = "sherpa-onnx-cohere-transcribe-2.0-nano-int8/cohere-decoder.int8.onnx";
  const char *tokens_filename = "sherpa-onnx-cohere-transcribe-2.0-nano-int8/tokens.txt";
  // clang-format on
  const char *provider = "cpu";

  const SherpaOnnxWave *wave = SherpaOnnxReadWave(wav_filename);
  if (wave == NULL) {
    fprintf(stderr, "Failed to read %s\n", wav_filename);
    return -1;
  }

  SherpaOnnxOfflineModelConfig offline_model_config;
  memset(&offline_model_config, 0, sizeof(offline_model_config));
  offline_model_config.debug = 0;
  offline_model_config.num_threads = 1;
  offline_model_config.provider = provider;
  offline_model_config.tokens = tokens_filename;
  offline_model_config.cohere_transcribe.encoder = encoder_filename;
  offline_model_config.cohere_transcribe.decoder = decoder_filename;

  SherpaOnnxOfflineRecognizerConfig recognizer_config;
  memset(&recognizer_config, 0, sizeof(recognizer_config));
  recognizer_config.decoding_method = "greedy_search";
  recognizer_config.model_config = offline_model_config;

  const SherpaOnnxOfflineRecognizer *recognizer =
      SherpaOnnxCreateOfflineRecognizer(&recognizer_config);

  if (recognizer == NULL) {
    fprintf(stderr, "Please check your config!\n");
    SherpaOnnxFreeWave(wave);
    return -1;
  }

  const SherpaOnnxOfflineStream *stream =
      SherpaOnnxCreateOfflineStream(recognizer);

  // This example uses an English file, so it supplies the explicit language.
  // For v2, use "auto" instead to detect the spoken language:
  // SherpaOnnxOfflineStreamSetOption(stream, "language", "auto");
  // v1 requires an explicit code such as "en" or "zh".
  SherpaOnnxOfflineStreamSetOption(stream, "language", "en");
  // For v2, uncomment this line to remove fillers and repetitions. The
  // default transcript mode is "verbatim".
  // SherpaOnnxOfflineStreamSetOption(stream, "transcript_mode", "clean");

  SherpaOnnxAcceptWaveformOffline(stream, wave->sample_rate, wave->samples,
                                  wave->num_samples);
  SherpaOnnxDecodeOfflineStream(recognizer, stream);
  const SherpaOnnxOfflineRecognizerResult *result =
      SherpaOnnxGetOfflineStreamResult(stream);

  fprintf(stderr, "Decoded text: %s\n", result->text);

  SherpaOnnxDestroyOfflineRecognizerResult(result);
  SherpaOnnxDestroyOfflineStream(stream);
  SherpaOnnxDestroyOfflineRecognizer(recognizer);
  SherpaOnnxFreeWave(wave);

  return 0;
}
