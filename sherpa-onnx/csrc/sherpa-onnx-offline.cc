// sherpa-onnx/csrc/sherpa-onnx-offline.cc
//
// Copyright (c)  2022-2023  Xiaomi Corporation

#include <stdio.h>

#include <algorithm>
#include <chrono>
#include <string>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/offline-recognizer.h"
#include "sherpa-onnx/csrc/parse-options.h"
#include "sherpa-onnx/csrc/wave-reader.h"

int main(int32_t argc, char *argv[]) {
  const char *kUsageMessage = R"usage(
Speech recognition using non-streaming models with sherpa-onnx.

Usage:

(1) Transducer from icefall

See https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-transducer/index.html

  ./bin/sherpa-onnx-offline \
    --tokens=/path/to/tokens.txt \
    --encoder=/path/to/encoder.onnx \
    --decoder=/path/to/decoder.onnx \
    --joiner=/path/to/joiner.onnx \
    --num-threads=1 \
    --decoding-method=greedy_search \
    /path/to/foo.wav [bar.wav foobar.wav ...]

TinyASR (Korean, greedy search)

See https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models

  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zapformer-ko-int8.tar.bz2
  tar xvf sherpa-onnx-tiny-asr-zapformer-ko-int8.tar.bz2

  ./bin/sherpa-onnx-offline \
    --tokens=./sherpa-onnx-tiny-asr-zapformer-ko-int8/tokens.txt \
    --encoder=./sherpa-onnx-tiny-asr-zapformer-ko-int8/encoder.int8.onnx \
    --decoder=./sherpa-onnx-tiny-asr-zapformer-ko-int8/decoder.int8.onnx \
    --joiner=./sherpa-onnx-tiny-asr-zapformer-ko-int8/joiner.int8.onnx \
    --decoding-method=greedy_search \
    ./sherpa-onnx-tiny-asr-zapformer-ko-int8/test_wavs/0.wav

(2) Paraformer from FunASR

See https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-paraformer/index.html

  ./bin/sherpa-onnx-offline \
    --tokens=/path/to/tokens.txt \
    --paraformer=/path/to/model.onnx \
    --num-threads=1 \
    --decoding-method=greedy_search \
    /path/to/foo.wav [bar.wav foobar.wav ...]

(3) Moonshine models

See https://k2-fsa.github.io/sherpa/onnx/moonshine/index.html

  ./bin/sherpa-onnx-offline \
    --moonshine-preprocessor=/Users/fangjun/open-source/sherpa-onnx/scripts/moonshine/preprocess.onnx \
    --moonshine-encoder=/Users/fangjun/open-source/sherpa-onnx/scripts/moonshine/encode.int8.onnx \
    --moonshine-uncached-decoder=/Users/fangjun/open-source/sherpa-onnx/scripts/moonshine/uncached_decode.int8.onnx \
    --moonshine-cached-decoder=/Users/fangjun/open-source/sherpa-onnx/scripts/moonshine/cached_decode.int8.onnx \
    --tokens=/Users/fangjun/open-source/sherpa-onnx/scripts/moonshine/tokens.txt \
    --num-threads=1 \
    /path/to/foo.wav [bar.wav foobar.wav ...]

(4) Whisper models

See https://k2-fsa.github.io/sherpa/onnx/pretrained_models/whisper/tiny.en.html

  ./bin/sherpa-onnx-offline \
    --whisper-encoder=./sherpa-onnx-whisper-base.en/base.en-encoder.int8.onnx \
    --whisper-decoder=./sherpa-onnx-whisper-base.en/base.en-decoder.int8.onnx \
    --tokens=./sherpa-onnx-whisper-base.en/base.en-tokens.txt \
    --num-threads=1 \
    /path/to/foo.wav [bar.wav foobar.wav ...]

(5) NeMo CTC models

See https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-ctc/index.html

  ./bin/sherpa-onnx-offline \
    --tokens=./sherpa-onnx-nemo-ctc-en-conformer-medium/tokens.txt \
    --nemo-ctc-model=./sherpa-onnx-nemo-ctc-en-conformer-medium/model.onnx \
    --num-threads=2 \
    --decoding-method=greedy_search \
    --debug=false \
    ./sherpa-onnx-nemo-ctc-en-conformer-medium/test_wavs/0.wav \
    ./sherpa-onnx-nemo-ctc-en-conformer-medium/test_wavs/1.wav \
    ./sherpa-onnx-nemo-ctc-en-conformer-medium/test_wavs/8k.wav

(6) TDNN CTC model for the yesno recipe from icefall

See https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-ctc/yesno/index.html
      //
  ./build/bin/sherpa-onnx-offline \
    --sample-rate=8000 \
    --feat-dim=23 \
    --tokens=./sherpa-onnx-tdnn-yesno/tokens.txt \
    --tdnn-model=./sherpa-onnx-tdnn-yesno/model-epoch-14-avg-2.onnx \
    ./sherpa-onnx-tdnn-yesno/test_wavs/0_0_0_1_0_0_0_1.wav \
    ./sherpa-onnx-tdnn-yesno/test_wavs/0_0_1_0_0_0_1_0.wav

(7) Kaldi nnet3 models (exported with scripts/vosk)

  ./bin/sherpa-onnx-offline \
    --kaldi-model-dir=/path/to/vosk-model-xxx-onnx \
    /path/to/foo.wav [bar.wav foobar.wav ...]

(8) FunASR-nano models

See https://github.com/FunAudioLLM/Fun-ASR-Nano-2512

  ./bin/sherpa-onnx-offline \
    --funasr-nano-encoder-adaptor=/path/to/encoder_adaptor.onnx \
    --funasr-nano-llm=/path/to/llm.onnx \
    --funasr-nano-tokenizer=/path/to/Qwen3-0.6B \
    --funasr-nano-embedding=/path/to/embedding.onnx \
    /path/to/foo.wav [bar.wav foobar.wav ...]

Note: Each file is decoded on its own. --batch-size=N passes up to N files at
a time to the recognizer. Some models still decode them one by one. The others
pad them to the longest, which costs memory that grows with N and can change a
quantized model's output.

foo.wav should be of single channel, 16-bit PCM encoded wave file; its
sampling rate can be arbitrary and does not need to be 16kHz.

Please refer to
https://k2-fsa.github.io/sherpa/onnx/pretrained_models/index.html
for a list of pre-trained models to download.
)usage";

  sherpa_onnx::ParseOptions po(kUsageMessage);
  sherpa_onnx::OfflineRecognizerConfig config;
  config.Register(&po);
  int32_t num_run = 1;
  po.Register("num-run", &num_run,
              "Number of decoding runs with fresh streams and one recognizer. "
              "The average RTF excludes the first run. Must be positive.");

  std::string length_reward;
  po.Register("length-reward", &length_reward,
              "Per-token reward for modified_beam_search with NeMo TDT "
              "models. It is passed to each stream via "
              "SetOption(\"length_reward\", ...) as given. "
              "Empty (the default) leaves it unset.");

  std::string mode;
  po.Register("mode", &mode,
              "Per-stream mode for mode-aware NeMo decoders, such as "
              "Haas-ja-v1.5. Use verbatim (default) or intended.");

  // One file per model call unless asked: a padded batch of every file given
  // needs memory quadratic in the longest one times the file count (a few
  // hundred clips asked for 234 GB), and padding changes what a dynamically
  // quantized model computes for the shorter files.
  int32_t batch_size = 1;
  po.Register("batch-size", &batch_size,
              "Maximum number of files passed to the recognizer at a time. "
              "Models that support batching pad them to the longest. 1 (the "
              "default) decodes each file on its own.");

  po.Read(argc, argv);
  if (num_run < 1) {
    fprintf(stderr, "--num-run must be positive\n");
    return -1;
  }
  if (batch_size < 1) {
    fprintf(stderr, "--batch-size must be positive\n");
    return -1;
  }
  if (po.NumArgs() < 1) {
    fprintf(stderr, "Error: Please provide at least 1 wave file.\n\n");
    po.PrintUsage();
    SHERPA_ONNX_EXIT(EXIT_FAILURE);
  }

  fprintf(stderr, "%s\n", config.ToString().c_str());

  if (!config.Validate()) {
    fprintf(stderr, "Errors in config!\n");
    return -1;
  }

  fprintf(stderr, "Creating recognizer ...\n");
  const auto begin_init = std::chrono::steady_clock::now();

  sherpa_onnx::OfflineRecognizer recognizer(config);

  const auto end_init = std::chrono::steady_clock::now();
  float elapsed_seconds_init =
      std::chrono::duration_cast<std::chrono::milliseconds>(end_init -
                                                            begin_init)
          .count() /
      1000.;
  fprintf(stderr, "recognizer created in %.3f s\n", elapsed_seconds_init);

  double total_rtf = 0;
  for (int32_t run = 0; run < num_run; ++run) {
    if (num_run > 1) {
      fprintf(stderr, "Run %d/%d\n", run + 1, num_run);
    }
    fprintf(stderr, "Started\n");
    const auto begin = std::chrono::steady_clock::now();

    std::vector<std::unique_ptr<sherpa_onnx::OfflineStream>> ss;
    std::vector<sherpa_onnx::OfflineStream *> ss_pointers;
    float duration = 0;
    for (int32_t i = 1; i <= po.NumArgs(); ++i) {
      std::string wav_filename = po.GetArg(i);
      int32_t sampling_rate = -1;
      bool is_ok = false;
      std::vector<float> samples =
          sherpa_onnx::ReadWave(wav_filename, &sampling_rate, &is_ok);
      if (!is_ok) {
        fprintf(stderr, "Failed to read '%s'\n", wav_filename.c_str());
        return -1;
      }
      duration += samples.size() / static_cast<float>(sampling_rate);

      auto s = recognizer.CreateStream();
      if (!length_reward.empty()) {
        s->SetOption("length_reward", length_reward);
      }
      if (!mode.empty()) {
        s->SetOption("mode", mode);
      }
      s->AcceptWaveform(sampling_rate, samples.data(), samples.size());

      ss.push_back(std::move(s));
      ss_pointers.push_back(ss.back().get());
    }

    const int32_t num_streams = static_cast<int32_t>(ss_pointers.size());
    for (int32_t first = 0; first < num_streams; first += batch_size) {
      recognizer.DecodeStreams(ss_pointers.data() + first,
                               std::min(batch_size, num_streams - first));
    }

    const auto end = std::chrono::steady_clock::now();

    fprintf(stderr, "Done!\n\n");
    for (int32_t i = 1; i <= po.NumArgs(); ++i) {
      fprintf(stderr, "%s\n", po.GetArg(i).c_str());
      fprintf(stdout, "%s\n", ss[i - 1]->GetResult().AsJsonString().c_str());
      fprintf(stderr, "----\n");
    }

    double elapsed_seconds = std::chrono::duration<double>(end - begin).count();

    fprintf(stderr, "num threads: %d\n", config.model_config.num_threads);
    fprintf(stderr, "decoding method: %s\n", config.decoding_method.c_str());
    if (config.decoding_method == "modified_beam_search") {
      fprintf(stderr, "max active paths: %d\n", config.max_active_paths);
    }

    fprintf(stderr, "Elapsed seconds: %.3f s\n", elapsed_seconds);
    double rtf = elapsed_seconds / duration;
    fprintf(stderr, "Real time factor (RTF): %.3f / %.3f = %.3f\n",
            elapsed_seconds, duration, rtf);
    if (run == 0) {
      fprintf(stderr, "First run RTF: %.3f (%.3f s / %.3f s)\n", rtf,
              elapsed_seconds, duration);
    } else {
      total_rtf += rtf;
    }
  }

  if (num_run > 1) {
    fprintf(stderr, "Average RTF excluding first run (%d runs): %.3f\n",
            num_run - 1, total_rtf / (num_run - 1));
  }

  return 0;
}
