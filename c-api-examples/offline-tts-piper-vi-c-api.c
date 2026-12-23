// c-api-examples/offline-tts-piper-vi-c-api.c
//
// Copyright (c)  2026  Tran Hoai Phu

// This file shows how to use sherpa-onnx C API for Vietnamese TTS with a
// Piper VITS model using lexicon-based phonemization and text normalization
// (no espeak-ng data required).
//
// clang-format off
/*
Usage

wget https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-vi_VN-vais1000-medium.tar.bz2
tar xf vits-piper-vi_VN-vais1000-medium.tar.bz2
rm vits-piper-vi_VN-vais1000-medium.tar.bz2

wget https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/lexicon-vi.txt

wget https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vietnamese-tn.tar.bz2
tar xf vietnamese-tn.tar.bz2
rm vietnamese-tn.tar.bz2

./offline-tts-piper-vi-c-api

 */
// clang-format on

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "sherpa-onnx/c-api/c-api.h"

static int32_t ProgressCallback(const float *samples, int32_t num_samples,
                                float progress, void *arg) {
  (void)samples;
  (void)num_samples;
  (void)arg;
  fprintf(stderr, "Progress: %.3f%%\n", progress * 100);
  return 1;
}

int32_t main(void) {
  const char *filename = "./generated-piper-vi-c.wav";
  const char *text =
      "Xin chào các bạn. Hôm nay là ngày 20/11/2026, "
      "cuộc họp bắt đầu lúc 9h30 tại Hà Nội. "
      "Giá vé là 150.000đ, giảm 15% so với năm ngoái.";

  SherpaOnnxOfflineTtsConfig config;
  memset(&config, 0, sizeof(config));
  config.model.vits.model =
      "./vits-piper-vi_VN-vais1000-medium/vi_VN-vais1000-medium.onnx";
  config.model.vits.tokens = "./vits-piper-vi_VN-vais1000-medium/tokens.txt";
  config.model.vits.lexicon = "./lexicon-vi.txt";
  config.rule_fsts = "./vietnamese-tn/vietnamese_tn.fst";
  config.model.num_threads = 1;
  config.model.provider = "cpu";
  config.model.debug = 1;

  const SherpaOnnxOfflineTts *tts = SherpaOnnxCreateOfflineTts(&config);
  if (tts == NULL) {
    fprintf(stderr, "Failed to create OfflineTts. Check model paths.\n");
    return -1;
  }

  SherpaOnnxGenerationConfig cfg;
  memset(&cfg, 0, sizeof(cfg));
  cfg.silence_scale = 0.2f;
  cfg.sid = 0;
  cfg.speed = 1.0f;

  const SherpaOnnxGeneratedAudio *audio =
      SherpaOnnxOfflineTtsGenerateWithConfig(tts, text, &cfg, ProgressCallback,
                                             NULL);
  if (audio == NULL || audio->n <= 0 || audio->sample_rate <= 0) {
    fprintf(stderr, "Failed to generate audio.\n");
    if (audio != NULL) {
      SherpaOnnxDestroyOfflineTtsGeneratedAudio(audio);
    }
    SherpaOnnxDestroyOfflineTts(tts);
    return -1;
  }

  int32_t ok =
      SherpaOnnxWriteWave(audio->samples, audio->n, audio->sample_rate,
                          filename);
  SherpaOnnxDestroyOfflineTtsGeneratedAudio(audio);
  SherpaOnnxDestroyOfflineTts(tts);

  if (!ok) {
    fprintf(stderr, "Failed to write %s\n", filename);
    return -1;
  }

  fprintf(stderr, "Input text is: %s\n", text);
  fprintf(stderr, "Speaker ID is: %d\n", cfg.sid);
  fprintf(stderr, "Saved to: %s\n", filename);

  return 0;
}
