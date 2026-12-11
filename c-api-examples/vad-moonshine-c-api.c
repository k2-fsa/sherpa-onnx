// c-api-examples/vad-moonshine-c-api.c
//
// Copyright (c)  2024  Xiaomi Corporation

//
// This file demonstrates how to use VAD + Moonshine with sherpa-onnx's C API.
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
// wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/Obama.wav
//
// wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-moonshine-tiny-en-int8.tar.bz2
// tar xvf sherpa-onnx-moonshine-tiny-en-int8.tar.bz2
// rm sherpa-onnx-moonshine-tiny-en-int8.tar.bz2
//
// clang-format on

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sherpa-onnx/c-api/c-api.h"

int32_t main() {
  const char *wav_filename = "./Obama.wav";
  if (!SherpaOnnxFileExists(wav_filename)) {
    fprintf(stderr, "Please download %s\n", wav_filename);
    return -1;
  }

  const char *vad_filename;
  int32_t use_silero_vad = 0;
  int32_t use_ten_vad = 0;
  int32_t use_fire_red_vad = 0;

  if (SherpaOnnxFileExists("./silero_vad.onnx")) {
    printf("Use silero-vad\n");
    vad_filename = "./silero_vad.onnx";
    use_silero_vad = 1;
  } else if (SherpaOnnxFileExists("./ten-vad.onnx")) {
    printf("Use ten-vad\n");
    vad_filename = "./ten-vad.onnx";
    use_ten_vad = 1;
  } else if (SherpaOnnxFileExists("./fire_red_vad.onnx")) {
    printf("Use FireRed VAD\n");
    vad_filename = "./fire_red_vad.onnx";
    use_fire_red_vad = 1;
  } else {
    fprintf(
        stderr,
        "Please provide silero_vad.onnx, ten-vad.onnx, or fire_red_vad.onnx\n");
    return -1;
  }

  const char *preprocessor =
      "./sherpa-onnx-moonshine-tiny-en-int8/preprocess.onnx";
  const char *encoder = "./sherpa-onnx-moonshine-tiny-en-int8/encode.int8.onnx";
  const char *uncached_decoder =
      "./sherpa-onnx-moonshine-tiny-en-int8/uncached_decode.int8.onnx";
  const char *cached_decoder =
      "./sherpa-onnx-moonshine-tiny-en-int8/cached_decode.int8.onnx";
  const char *tokens = "./sherpa-onnx-moonshine-tiny-en-int8/tokens.txt";

  const SherpaOnnxWave *wave = SherpaOnnxReadWave(wav_filename);
  if (wave == NULL) {
    fprintf(stderr, "Failed to read %s\n", wav_filename);
    return -1;
  }

  // Offline model config
  SherpaOnnxOfflineModelConfig offline_model_config;
  memset(&offline_model_config, 0, sizeof(offline_model_config));
  offline_model_config.debug = 0;
  offline_model_config.num_threads = 1;
  offline_model_config.provider = "cpu";
  offline_model_config.tokens = tokens;
  offline_model_config.moonshine.preprocessor = preprocessor;
  offline_model_config.moonshine.encoder = encoder;
  offline_model_config.moonshine.uncached_decoder = uncached_decoder;
  offline_model_config.moonshine.cached_decoder = cached_decoder;

  // Recognizer config
  SherpaOnnxOfflineRecognizerConfig recognizer_config;
  memset(&recognizer_config, 0, sizeof(recognizer_config));
  recognizer_config.decoding_method = "greedy_search";
  recognizer_config.model_config = offline_model_config;

  const SherpaOnnxOfflineRecognizer *recognizer =
      SherpaOnnxCreateOfflineRecognizer(&recognizer_config);

  if (recognizer == NULL) {
    fprintf(stderr, "Please check your recognizer config!\n");
    SherpaOnnxFreeWave(wave);
    return -1;
  }

  SherpaOnnxVadModelConfig vadConfig;
  memset(&vadConfig, 0, sizeof(vadConfig));
  if (use_silero_vad) {
    vadConfig.silero_vad.model = vad_filename;
    vadConfig.silero_vad.threshold = 0.25;
    vadConfig.silero_vad.min_silence_duration = 0.5;
    vadConfig.silero_vad.min_speech_duration = 0.5;
    vadConfig.silero_vad.max_speech_duration = 10;
    vadConfig.silero_vad.window_size = 512;
  } else if (use_ten_vad) {
    vadConfig.ten_vad.model = vad_filename;
    vadConfig.ten_vad.threshold = 0.25;
    vadConfig.ten_vad.min_silence_duration = 0.5;
    vadConfig.ten_vad.min_speech_duration = 0.5;
    vadConfig.ten_vad.max_speech_duration = 10;
    vadConfig.ten_vad.window_size = 256;
  } else if (use_fire_red_vad) {
    vadConfig.fire_red_vad.model = vad_filename;
    vadConfig.fire_red_vad.threshold = 0.5;
    vadConfig.fire_red_vad.min_silence_duration = 0.25;
    vadConfig.fire_red_vad.min_speech_duration = 0.25;
    vadConfig.fire_red_vad.max_speech_duration = 20;
  }

  vadConfig.num_threads = 1;
  vadConfig.debug = 1;

  const SherpaOnnxVoiceActivityDetector *vad =
      SherpaOnnxCreateVoiceActivityDetector(&vadConfig, 30);

  if (vad == NULL) {
    fprintf(stderr, "Please check your recognizer config!\n");
    SherpaOnnxFreeWave(wave);
    SherpaOnnxDestroyOfflineRecognizer(recognizer);
    return -1;
  }

  int32_t vad_sample_rate = SherpaOnnxVoiceActivityDetectorSampleRate(vad);

  const SherpaOnnxOnlineStream *vad_stream =
      SherpaOnnxVoiceActivityDetectorCreateStream(vad);
  if (vad_stream == NULL) {
    fprintf(stderr, "Failed to create VAD stream\n");
    SherpaOnnxDestroyVoiceActivityDetector(vad);
    SherpaOnnxDestroyOfflineRecognizer(recognizer);
    SherpaOnnxFreeWave(wave);
    return -1;
  }

  // The stream accepts arbitrary chunks; here, feed 0.1-second chunks. VAD
  // resamples internally.
  const float chunk_duration_seconds = 0.1f;  // Change to 0.2f for 200 ms.
  int32_t chunk_size = wave->sample_rate * chunk_duration_seconds > 0
                           ? wave->sample_rate * chunk_duration_seconds
                           : 1;
  int32_t i = 0;
  int32_t is_eof = 0;
  while (!is_eof) {
    if (i < wave->num_samples) {
      int32_t n = wave->num_samples - i;
      if (n > chunk_size) {
        n = chunk_size;
      }
      SherpaOnnxOnlineStreamAcceptWaveform(vad_stream, wave->sample_rate,
                                           wave->samples + i, n);
      i += n;
    } else {
      // Finishes input, processes remaining windows, and finalizes speech.
      SherpaOnnxVoiceActivityDetectorFlushWithStream(vad, vad_stream);
      is_eof = 1;
    }

    while (SherpaOnnxVoiceActivityDetectorIsReady(vad, vad_stream) ||
           !SherpaOnnxVoiceActivityDetectorEmptyWithStream(vad, vad_stream)) {
      if (SherpaOnnxVoiceActivityDetectorIsReady(vad, vad_stream)) {
        SherpaOnnxVoiceActivityDetectorProcess(vad, vad_stream);
      }
      while (!SherpaOnnxVoiceActivityDetectorEmptyWithStream(vad, vad_stream)) {
        const SherpaOnnxSpeechSegment *segment =
            SherpaOnnxVoiceActivityDetectorFrontWithStream(vad, vad_stream);
        SherpaOnnxVoiceActivityDetectorPopWithStream(vad, vad_stream);

        const SherpaOnnxOfflineStream *stream =
            SherpaOnnxCreateOfflineStream(recognizer);

        // Speech samples use the VAD model rate, not the input rate.
        SherpaOnnxAcceptWaveformOffline(stream, vad_sample_rate,
                                        segment->samples, segment->n);

        SherpaOnnxDecodeOfflineStream(recognizer, stream);

        const SherpaOnnxOfflineRecognizerResult *result =
            SherpaOnnxGetOfflineStreamResult(stream);

        double start = segment->start / (double)vad_sample_rate;
        double duration = segment->n / (double)vad_sample_rate;
        double stop = start + duration;

        fprintf(stderr, "%.3f -- %.3f: %s\n", start, stop, result->text);

        SherpaOnnxDestroyOfflineRecognizerResult(result);
        SherpaOnnxDestroyOfflineStream(stream);

        SherpaOnnxDestroySpeechSegment(segment);
      }
    }
  }

  SherpaOnnxDestroyOnlineStream(vad_stream);
  SherpaOnnxDestroyOfflineRecognizer(recognizer);
  SherpaOnnxDestroyVoiceActivityDetector(vad);
  SherpaOnnxFreeWave(wave);

  return 0;
}
