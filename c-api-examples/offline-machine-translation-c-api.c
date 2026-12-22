// c-api-examples/offline-machine-translation-c-api.c
//
// Copyright (c)  2026  Xiaomi Corporation

// This file shows how to use sherpa-onnx C API for offline machine
// translation.

// clang-format off
/*
Usage:

Please visit https://github.com/k2-fsa/sherpa-onnx/releases/tag/mt-models
for available machine translation models. The following uses the INT4
VoxNexus-MT model as an example:

wget https://github.com/k2-fsa/sherpa-onnx/releases/download/mt-models/sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
tar xvf sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
rm sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2

The model is subject to the VoxNexus MT Community License 1.0 and Google
Gemma Terms. Read the license files before using or redistributing it.

./offline-machine-translation-c-api

*/
// clang-format on

#include <stdio.h>
#include <string.h>

#include "sherpa-onnx/c-api/c-api.h"

static int32_t ProgressCallback(const char *source_text,
                                const char *target_text, int64_t source_begin,
                                int64_t source_end, int64_t input_tokens,
                                int64_t generated_tokens, float progress,
                                void *arg) {
  (void)arg;

  fprintf(stderr,
          "Chunk %.0f%% [%lld:%lld]\nSource: %s\nTarget: %s\n"
          "Input tokens: %lld, output tokens: %lld\n",
          progress * 100, (long long)source_begin, (long long)source_end,
          source_text, target_text, (long long)input_tokens,
          (long long)generated_tokens);

  return 1;
}

int32_t main() {
  SherpaOnnxOfflineMachineTranslationConfig config;
  memset(&config, 0, sizeof(config));

  config.model.voxnexus.encoder =
      "./sherpa-onnx-voxnexus-mt-0.6b-int4/encoder.onnx";
  config.model.voxnexus.decoder =
      "./sherpa-onnx-voxnexus-mt-0.6b-int4/decoder.onnx";
  config.model.voxnexus.tokenizer =
      "./sherpa-onnx-voxnexus-mt-0.6b-int4/tokenizer.json";
  config.model.num_threads = 1;
  config.model.provider = "cpu";
  config.model.debug = 0;
  config.source_language = "en";
  config.target_language = "zh";

  const SherpaOnnxOfflineMachineTranslation *translator =
      SherpaOnnxCreateOfflineMachineTranslation(&config);
  if (translator == NULL) {
    fprintf(stderr,
            "Failed to create OfflineMachineTranslation. Please check your "
            "config!\n");
    return -1;
  }

  SherpaOnnxOfflineTextStream *stream =
      SherpaOnnxOfflineMachineTranslationCreateStream(translator);
  if (stream == NULL) {
    fprintf(stderr, "Failed to create OfflineTextStream\n");
    SherpaOnnxDestroyOfflineMachineTranslation(translator);
    return -1;
  }

  SherpaOnnxOfflineTextStreamSetSourceText(
      stream,
      "Most of us take life for granted. We know that one day we must die, but "
      "usually we picture that day as far in the future. When we are in buoyant "
      "health, death is all but unimaginable. We seldom think of it. The days "
      "stretch out in an endless vista. So we go about our petty tasks, hardly "
      "aware of our listless attitude toward life.");
  SherpaOnnxOfflineMachineTranslationTranslateStream(translator, stream,
                                                     ProgressCallback, NULL);

  const char *json = SherpaOnnxOfflineMachineTranslationGetResultAsJson(stream);
  if (json == NULL) {
    fprintf(stderr, "Failed to get the translation result\n");
  } else {
    puts(json);
    SherpaOnnxOfflineMachineTranslationFreeText(json);
  }

  SherpaOnnxOfflineMachineTranslationDestroyStream(stream);
  SherpaOnnxDestroyOfflineMachineTranslation(translator);

  return 0;
}
