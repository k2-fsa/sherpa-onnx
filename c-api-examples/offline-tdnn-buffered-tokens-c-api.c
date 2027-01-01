// c-api-examples/offline-tdnn-buffered-tokens-c-api.c
//
// Copyright (c)  2026  Xiaomi Corporation

//
// This file demonstrates how to use a non-streaming TDNN model with
// sherpa-onnx's C API and with tokens loaded from a buffered string instead
// of from an external tokens.txt file.
// clang-format off
//
// wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tdnn-yesno.tar.bz2
// tar xvf sherpa-onnx-tdnn-yesno.tar.bz2
// rm sherpa-onnx-tdnn-yesno.tar.bz2
//
// clang-format on

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sherpa-onnx/c-api/c-api.h"

static size_t ReadFile(const char *filename, const char **buffer_out) {
  FILE *file = fopen(filename, "rb");
  if (file == NULL) {
    fprintf(stderr, "Failed to open %s\n", filename);
    return 0;
  }
  if (fseek(file, 0L, SEEK_END) != 0) {
    fprintf(stderr, "Failed to seek in %s\n", filename);
    fclose(file);
    return 0;
  }
  int64_t size = ftell(file);
  if (size <= 0) {
    fprintf(stderr, "File %s is empty or its size cannot be read\n", filename);
    fclose(file);
    return 0;
  }
  rewind(file);
  *buffer_out = malloc((size_t)size);
  if (*buffer_out == NULL) {
    fclose(file);
    fprintf(stderr, "Memory error\n");
    return 0;
  }
  size_t read_bytes = fread((void *)*buffer_out, 1, (size_t)size, file);
  if (read_bytes != (size_t)size) {
    fprintf(stderr, "Errors occurred in reading the file %s\n", filename);
    free((void *)*buffer_out);
    *buffer_out = NULL;
    fclose(file);
    return 0;
  }
  fclose(file);
  return read_bytes;
}

int32_t main() {
  const char *model_filename =
      "sherpa-onnx-tdnn-yesno/model-epoch-14-avg-2.onnx";
  const char *tokens_filename = "sherpa-onnx-tdnn-yesno/tokens.txt";
  const char *wav_filenames[] = {
      "sherpa-onnx-tdnn-yesno/test_wavs/0_0_0_1_0_0_0_1.wav",
      "sherpa-onnx-tdnn-yesno/test_wavs/0_0_1_0_0_0_1_0.wav",
      "sherpa-onnx-tdnn-yesno/test_wavs/0_0_1_0_0_1_1_1.wav",
      "sherpa-onnx-tdnn-yesno/test_wavs/0_0_1_0_1_0_0_1.wav",
      "sherpa-onnx-tdnn-yesno/test_wavs/0_0_1_1_0_0_0_1.wav",
      "sherpa-onnx-tdnn-yesno/test_wavs/0_0_1_1_0_1_1_0.wav",
  };

  // Read tokens.txt into memory. There is no need to write it to a temporary
  // file when the tokens are already embedded in or decrypted by the app.
  const char *tokens_buf = NULL;
  size_t tokens_buf_size = ReadFile(tokens_filename, &tokens_buf);
  if (tokens_buf_size < 1) {
    fprintf(stderr, "Please check your tokens.txt!\n");
    free((void *)tokens_buf);
    return -1;
  }

  // Recognizer config
  SherpaOnnxOfflineRecognizerConfig recognizer_config;
  memset(&recognizer_config, 0, sizeof(recognizer_config));
  recognizer_config.decoding_method = "greedy_search";
  recognizer_config.feat_config.sample_rate = 8000;
  recognizer_config.feat_config.feature_dim = 23;
  recognizer_config.model_config.debug = 1;
  recognizer_config.model_config.num_threads = 1;
  recognizer_config.model_config.provider = "cpu";
  recognizer_config.model_config.tdnn.model = model_filename;
  // Set tokens_buf instead of tokens. Do not set both.
  recognizer_config.model_config.tokens_buf = tokens_buf;
  recognizer_config.model_config.tokens_buf_size = (int32_t)tokens_buf_size;

  const SherpaOnnxOfflineRecognizer *recognizer =
      SherpaOnnxCreateOfflineRecognizer(&recognizer_config);

  // The recognizer copies tokens_buf while it is being created.
  free((void *)tokens_buf);
  tokens_buf = NULL;

  if (recognizer == NULL) {
    fprintf(stderr, "Please check your config!\n");
    return -1;
  }

  int32_t num_wavs = sizeof(wav_filenames) / sizeof(wav_filenames[0]);
  for (int32_t i = 0; i < num_wavs; ++i) {
    const SherpaOnnxWave *wave = SherpaOnnxReadWave(wav_filenames[i]);
    if (wave == NULL) {
      fprintf(stderr, "Failed to read %s\n", wav_filenames[i]);
      SherpaOnnxDestroyOfflineRecognizer(recognizer);
      return -1;
    }

    const SherpaOnnxOfflineStream *stream =
        SherpaOnnxCreateOfflineStream(recognizer);
    SherpaOnnxAcceptWaveformOffline(stream, wave->sample_rate, wave->samples,
                                    wave->num_samples);
    SherpaOnnxDecodeOfflineStream(recognizer, stream);
    const SherpaOnnxOfflineRecognizerResult *result =
        SherpaOnnxGetOfflineStreamResult(stream);

    fprintf(stderr, "%s: %s\n", wav_filenames[i], result->text);

    SherpaOnnxDestroyOfflineRecognizerResult(result);
    SherpaOnnxDestroyOfflineStream(stream);
    SherpaOnnxFreeWave(wave);
  }

  SherpaOnnxDestroyOfflineRecognizer(recognizer);

  return 0;
}
