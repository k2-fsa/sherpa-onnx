// wasm/sherpa-onnx-wasm-main-vad.cc
//
// Copyright (c)  2024  Xiaomi Corporation
#include <stddef.h>
#include <stdio.h>

#include <algorithm>
#include <memory>

#include "sherpa-onnx/c-api/c-api.h"

// see also
// https://emscripten.org/docs/porting/connecting_cpp_and_javascript/Interacting-with-code.html

extern "C" {

static_assert(sizeof(SherpaOnnxSileroVadModelConfig) == 6 * 4, "");
static_assert(sizeof(SherpaOnnxTenVadModelConfig) == 6 * 4, "");
static_assert(sizeof(SherpaOnnxFireRedVadModelConfig) == 5 * 4, "");
static_assert(sizeof(SherpaOnnxNomoPvadModelConfig) == 9 * 4, "");

static_assert(sizeof(SherpaOnnxVadModelConfig) ==
                  sizeof(SherpaOnnxSileroVadModelConfig) + 4 * 4 +
                      sizeof(SherpaOnnxTenVadModelConfig) +
                      sizeof(SherpaOnnxFireRedVadModelConfig) +
                      sizeof(SherpaOnnxNomoPvadModelConfig),
              "");
static_assert(offsetof(SherpaOnnxVadModelConfig, fire_red_vad) == 64, "");
static_assert(offsetof(SherpaOnnxVadModelConfig, nomo_pvad) == 84, "");

void MyPrint(SherpaOnnxVadModelConfig *config) {
  auto silero_vad = &config->silero_vad;
  auto ten_vad = &config->ten_vad;
  auto fire_red_vad = &config->fire_red_vad;

  fprintf(stdout, "----------silero_vad config----------\n");
  fprintf(stdout, "model: %s\n", silero_vad->model);
  fprintf(stdout, "threshold: %.3f\n", silero_vad->threshold);
  fprintf(stdout, "min_silence_duration: %.3f\n",
          silero_vad->min_silence_duration);
  fprintf(stdout, "min_speech_duration: %.3f\n",
          silero_vad->min_speech_duration);
  fprintf(stdout, "window_size: %d\n", silero_vad->window_size);
  fprintf(stdout, "max_speech_duration: %.3f\n",
          silero_vad->max_speech_duration);

  fprintf(stdout, "----------ten_vad config----------\n");
  fprintf(stdout, "model: %s\n", ten_vad->model);
  fprintf(stdout, "threshold: %.3f\n", ten_vad->threshold);
  fprintf(stdout, "min_silence_duration: %.3f\n",
          ten_vad->min_silence_duration);
  fprintf(stdout, "min_speech_duration: %.3f\n", ten_vad->min_speech_duration);
  fprintf(stdout, "window_size: %d\n", ten_vad->window_size);
  fprintf(stdout, "max_speech_duration: %.3f\n", ten_vad->max_speech_duration);

  fprintf(stdout, "----------fire_red_vad config----------\n");
  fprintf(stdout, "model: %s\n", fire_red_vad->model);
  fprintf(stdout, "threshold: %.3f\n", fire_red_vad->threshold);
  fprintf(stdout, "min_silence_duration: %.3f\n",
          fire_red_vad->min_silence_duration);
  fprintf(stdout, "min_speech_duration: %.3f\n",
          fire_red_vad->min_speech_duration);
  fprintf(stdout, "max_speech_duration: %.3f\n",
          fire_red_vad->max_speech_duration);

  fprintf(stdout, "----------config----------\n");

  fprintf(stdout, "num_threads: %d\n", config->num_threads);

  fprintf(stdout, "provider: %s\n", config->provider);
  fprintf(stdout, "debug: %d\n", config->debug);
}

void CopyHeap(const char *src, int32_t num_bytes, char *dst) {
  std::copy(src, src + num_bytes, dst);
}
}
