// sherpa-onnx/csrc/sherpa-onnx-offline-machine-translation.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <utility>

#include "sherpa-onnx/csrc/offline-machine-translation.h"
#include "sherpa-onnx/csrc/parse-options.h"

int main(int32_t argc, char *argv[]) {
  const char *usage = R"usage(
Offline machine translation with sherpa-onnx.

Download more machine translation models from:
  https://github.com/k2-fsa/sherpa-onnx/releases/tag/mt-models

Download the INT4 VoxNexus-MT model from the sherpa-onnx GitHub release:

  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/mt-models/sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
  tar xvf sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2

Create a source text file:

  echo "The meeting starts at nine tomorrow morning." > input.txt

Translate English to Simplified Chinese from a text file:

  ./build/bin/sherpa-onnx-offline-machine-translation \
    --voxnexus-mt-encoder=sherpa-onnx-voxnexus-mt-0.6b-int4/encoder.onnx \
    --voxnexus-mt-decoder=sherpa-onnx-voxnexus-mt-0.6b-int4/decoder.onnx \
    --voxnexus-mt-tokenizer=sherpa-onnx-voxnexus-mt-0.6b-int4/tokenizer.json \
    --source-language=en \
    --target-language=zh \
    --text-file=input.txt

Translate text passed as a quoted command-line argument:

  ./build/bin/sherpa-onnx-offline-machine-translation \
    --voxnexus-mt-encoder=sherpa-onnx-voxnexus-mt-0.6b-int4/encoder.onnx \
    --voxnexus-mt-decoder=sherpa-onnx-voxnexus-mt-0.6b-int4/decoder.onnx \
    --voxnexus-mt-tokenizer=sherpa-onnx-voxnexus-mt-0.6b-int4/tokenizer.json \
    --source-language=en \
    --target-language=zh \
    --text="The meeting starts at nine tomorrow morning."

The canonical language tags also work:

  --source-language=eng_Latn
  --target-language=zho_Hans

Pass exactly one of --text-file or --text. Use --text-file=- to read source
text from standard input. Long input is divided into source-text chunks. Each
chunk is a bounded group of tokens controlled by --max-source-tokens; the
splitter tries to prefer paragraph, sentence, and whitespace boundaries. Run
--help to view all available options.

The encoder and decoder can contain embedded weights or reference external
ONNX data files. When using external data, keep shared_weights.data beside
the ONNX files as provided by the model package.
)usage";

  sherpa_onnx::ParseOptions po(usage);
  sherpa_onnx::OfflineMachineTranslationConfig config;
  config.Register(&po);

  int32_t stop_after_chunks = -1;
  std::string text_file;
  std::string command_text;

  po.Register("text-file", &text_file,
              "Read source text from this file, or - for standard input");
  po.Register("text", &command_text, "Source text to translate");
  po.Register("stop-after-chunks", &stop_after_chunks,
              "Stop after this many source-text chunks (bounded token groups; "
              "<= 0 disables stopping)");

  po.Read(argc, argv);
  if (po.NumArgs() != 0 || text_file.empty() == command_text.empty()) {
    po.PrintUsage();
    return 1;
  }

  if (!config.Validate()) {
    return 1;
  }

  std::string text;
  if (!text_file.empty()) {
    if (text_file == "-") {
      text.assign(std::istreambuf_iterator<char>(std::cin),
                  std::istreambuf_iterator<char>());
    } else {
      std::ifstream is(text_file);
      if (!is) {
        std::cerr << "Failed to open source text file: '" << text_file << "'\n";
        return 1;
      }

      text.assign(std::istreambuf_iterator<char>(is),
                  std::istreambuf_iterator<char>());
    }
  } else {
    text = std::move(command_text);
  }

  auto load_start = std::chrono::steady_clock::now();
  sherpa_onnx::OfflineMachineTranslation translator(config);
  auto load_end = std::chrono::steady_clock::now();

  auto stream = translator.CreateStream();
  stream->SetSourceText(std::move(text));
  const std::string &source_text = stream->GetSourceText();
  auto translate_start = std::chrono::steady_clock::now();
  int32_t chunk_count = 0;
  translator.TranslateStream(
      stream.get(),
      [stop_after_chunks, &source_text](
          const sherpa_onnx::OfflineTranslationChunkResult &chunk,
          float progress, void *user_data) -> int32_t {
        auto &chunk_count = *static_cast<int32_t *>(user_data);
        ++chunk_count;

        std::string source_chunk;
        if (chunk.source_begin >= 0 && chunk.source_end >= chunk.source_begin &&
            chunk.source_end <= static_cast<int64_t>(source_text.size())) {
          source_chunk = source_text.substr(
              static_cast<size_t>(chunk.source_begin),
              static_cast<size_t>(chunk.source_end - chunk.source_begin));
        }

        std::cerr << "Chunk " << chunk_count << ": " << (progress * 100)
                  << "% source processed, " << chunk.input_tokens
                  << " input tokens, " << chunk.generated_tokens
                  << " output tokens\n";
        std::cout << "Source: " << source_chunk << "\n"
                  << "Target: " << chunk.text << "\n\n"
                  << std::flush;

        if (stop_after_chunks > 0 && chunk_count >= stop_after_chunks) {
          return 0;
        }

        return 1;
      },
      &chunk_count);
  auto translate_end = std::chrono::steady_clock::now();

  const auto &result = stream->GetResult();
  double load_seconds =
      std::chrono::duration<double>(load_end - load_start).count();
  double translate_seconds =
      std::chrono::duration<double>(translate_end - translate_start).count();
  double input_tokens_per_second =
      translate_seconds > 0
          ? static_cast<double>(result.input_tokens) / translate_seconds
          : 0;
  double output_tokens_per_second =
      translate_seconds > 0
          ? static_cast<double>(result.generated_tokens) / translate_seconds
          : 0;
  std::cerr << "Model load time: " << load_seconds << " s\n"
            << "Translation time: " << translate_seconds << " s\n"
            << "Chunks: " << result.chunks.size() << "\n"
            << "Input tokens: " << result.input_tokens << " ("
            << input_tokens_per_second << " tokens/s)\n"
            << "Generated tokens: " << result.generated_tokens << " ("
            << output_tokens_per_second << " tokens/s)\n"
            << "Complete: " << (result.complete ? "true" : "false") << "\n"
            << "Cancelled: " << (result.cancelled ? "true" : "false") << "\n";

  if (!result.error.empty()) {
    std::cerr << "Translation error: " << result.error << "\n";
    return 1;
  }

  return result.complete ? 0 : 2;
}
