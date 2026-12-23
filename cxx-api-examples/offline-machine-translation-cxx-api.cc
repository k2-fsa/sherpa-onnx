// cxx-api-examples/offline-machine-translation-cxx-api.cc
//
// Copyright (c)  2026  Xiaomi Corporation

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

./offline-machine-translation-cxx-api

*/
// clang-format on

#include <chrono>
#include <iostream>
#include <string>

#include "sherpa-onnx/c-api/cxx-api.h"

static int32_t ProgressCallback(
    const sherpa_onnx::cxx::OfflineTranslationChunkResult &chunk,
    float progress) {
  std::cout << "Chunk " << progress * 100 << "% [" << chunk.source_begin << ":"
            << chunk.source_end << "]\n"
            << "Source: " << chunk.source_text << "\n"
            << "Target: " << chunk.text << "\n"
            << "Input tokens: " << chunk.input_tokens
            << ", output tokens: " << chunk.generated_tokens
            << ", finish: " << chunk.finish_reason
            << ", token IDs: " << chunk.token_ids.size() << "\n";
  return 1;
}

int32_t main() {
  using namespace sherpa_onnx::cxx;  // NOLINT

  OfflineMachineTranslationConfig config;
  config.model.voxnexus.encoder =
      "./sherpa-onnx-voxnexus-mt-0.6b-int4/encoder.onnx";
  config.model.voxnexus.decoder =
      "./sherpa-onnx-voxnexus-mt-0.6b-int4/decoder.onnx";
  config.model.voxnexus.tokenizer =
      "./sherpa-onnx-voxnexus-mt-0.6b-int4/tokenizer.json";
  config.model.num_threads = 1;
  config.model.debug = false;
  config.model.provider = "cpu";
  config.source_language = "en";
  config.target_language = "zh";

  OfflineMachineTranslation translator =
      OfflineMachineTranslation::Create(config);
  if (!translator.Get()) {
    std::cerr << "Failed to create machine translation model. Please check "
                 "your config\n";
    return -1;
  }

  const std::string source_text =
      "Most of us take life for granted. We know that one day we must die, "
      "but usually we picture that day as far in the future. When we are in "
      "buoyant health, death is all but unimaginable. We seldom think of it. "
      "The days stretch out in an endless vista. So we go about our petty "
      "tasks, hardly aware of our listless attitude toward life.";
  OfflineTextStream stream = translator.CreateStream();
  stream.SetSourceText(source_text);

  const auto start = std::chrono::steady_clock::now();
  translator.TranslateStream(&stream, ProgressCallback);
  const auto end = std::chrono::steady_clock::now();

  const OfflineTranslationResult result = stream.GetResult();
  const double elapsed = std::chrono::duration<double>(end - start).count();

  std::cout << "Complete: " << (result.complete ? "true" : "false") << "\n"
            << "Input tokens: " << result.input_tokens << "\n"
            << "Generated tokens: " << result.generated_tokens << "\n"
            << "Translation time: " << elapsed << " s\n";

  if (elapsed > 0) {
    std::cout << "Input/output tokens per second: "
              << result.input_tokens / elapsed << " / "
              << result.generated_tokens / elapsed << "\n";
  }

  return result.complete ? 0 : -1;
}
