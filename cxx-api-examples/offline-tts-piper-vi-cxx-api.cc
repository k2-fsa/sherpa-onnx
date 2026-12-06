// cxx-api-examples/offline-tts-piper-vi-cxx-api.cc
//
// Copyright (c)  2026  Tran Hoai Phu

// This file shows how to use sherpa-onnx CXX API for Vietnamese TTS with a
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

./offline-tts-piper-vi-cxx-api

 */
// clang-format on

#include <cstdint>
#include <cstdio>
#include <string>

#include "sherpa-onnx/c-api/cxx-api.h"

static int32_t ProgressCallback(const float * /*samples*/,
                                int32_t /*num_samples*/, float progress,
                                void * /*arg*/) {
  fprintf(stderr, "Progress: %.3f%%\n", progress * 100);
  return 1;
}

int32_t main() {
  using namespace sherpa_onnx::cxx;  // NOLINT
  OfflineTtsConfig config;

  config.model.vits.model =
      "./vits-piper-vi_VN-vais1000-medium/vi_VN-vais1000-medium.onnx";
  config.model.vits.tokens = "./vits-piper-vi_VN-vais1000-medium/tokens.txt";
  config.model.vits.lexicon = "./lexicon-vi.txt";
  config.rule_fsts = "./vietnamese-tn/vietnamese_tn.fst";

  config.model.num_threads = 1;
  config.model.debug = true;

  auto tts = OfflineTts::Create(config);
  if (!tts.Get()) {
    fprintf(stderr, "Failed to create OfflineTts. Check model paths.\n");
    return -1;
  }

  std::string filename = "./generated-piper-vi-cxx.wav";
  std::string text =
      "Xin chào các bạn. Hôm nay là ngày 20/11/2026, "
      "cuộc họp bắt đầu lúc 9h30 tại Hà Nội. "
      "Giá vé là 150.000đ, giảm 15% so với năm ngoái.";

  GenerationConfig gen_config;
  gen_config.sid = 0;
  gen_config.speed = 1.0f;
  gen_config.silence_scale = 0.2f;

  GeneratedAudio audio = tts.Generate(text, gen_config, ProgressCallback);
  if (audio.samples.empty() || audio.sample_rate <= 0) {
    fprintf(stderr, "Failed to generate audio.\n");
    return -1;
  }

  if (!WriteWave(filename, {audio.samples, audio.sample_rate})) {
    fprintf(stderr, "Failed to write %s\n", filename.c_str());
    return -1;
  }

  fprintf(stderr, "Input text is: %s\n", text.c_str());
  fprintf(stderr, "Speaker ID is: %d\n", gen_config.sid);
  fprintf(stderr, "Saved to: %s\n", filename.c_str());

  return 0;
}
