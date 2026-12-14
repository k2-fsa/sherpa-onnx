// sherpa-onnx/csrc/sherpa-onnx.cc
//
// Copyright (c)  2022-2023  Xiaomi Corporation

#include <stdio.h>

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/online-recognizer.h"
#include "sherpa-onnx/csrc/online-stream.h"
#include "sherpa-onnx/csrc/parse-options.h"
#include "sherpa-onnx/csrc/symbol-table.h"
#include "sherpa-onnx/csrc/timer.h"
#include "sherpa-onnx/csrc/wave-reader.h"

typedef struct {
  std::unique_ptr<sherpa_onnx::OnlineStream> online_stream;
  float duration;
  float elapsed_seconds;
} Stream;

int main(int32_t argc, char *argv[]) {
  const char *kUsageMessage = R"usage(
Usage:

(1) Streaming transducer

  ./bin/sherpa-onnx \
    --tokens=/path/to/tokens.txt \
    --encoder=/path/to/encoder.onnx \
    --decoder=/path/to/decoder.onnx \
    --joiner=/path/to/joiner.onnx \
    --provider=cpu \
    --num-threads=2 \
    --decoding-method=greedy_search \
    /path/to/foo.wav [bar.wav foobar.wav ...]

(2) Streaming zipformer2 CTC

  wget -q https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-ctc-multi-zh-hans-2023-12-13.tar.bz2
  tar xvf sherpa-onnx-streaming-zipformer-ctc-multi-zh-hans-2023-12-13.tar.bz2

  ./bin/sherpa-onnx \
    --debug=1 \
    --zipformer2-ctc-model=./sherpa-onnx-streaming-zipformer-ctc-multi-zh-hans-2023-12-13/ctc-epoch-20-avg-1-chunk-16-left-128.onnx \
    --tokens=./sherpa-onnx-streaming-zipformer-ctc-multi-zh-hans-2023-12-13/tokens.txt \
    ./sherpa-onnx-streaming-zipformer-ctc-multi-zh-hans-2023-12-13/test_wavs/DEV_T0000000000.wav \
    ./sherpa-onnx-streaming-zipformer-ctc-multi-zh-hans-2023-12-13/test_wavs/DEV_T0000000001.wav \
    ./sherpa-onnx-streaming-zipformer-ctc-multi-zh-hans-2023-12-13/test_wavs/DEV_T0000000002.wav

(3) Streaming paraformer

  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-paraformer-bilingual-zh-en.tar.bz2
  tar xvf sherpa-onnx-streaming-paraformer-bilingual-zh-en.tar.bz2

  ./bin/sherpa-onnx \
    --tokens=./sherpa-onnx-streaming-paraformer-bilingual-zh-en/tokens.txt \
    --paraformer-encoder=./sherpa-onnx-streaming-paraformer-bilingual-zh-en/encoder.onnx \
    --paraformer-decoder=./sherpa-onnx-streaming-paraformer-bilingual-zh-en/decoder.onnx \
    ./sherpa-onnx-streaming-paraformer-bilingual-zh-en/test_wavs/0.wav

Note: It supports decoding multiple files in batches

Default value for num_threads is 2.
Valid values for decoding_method: greedy_search (default), modified_beam_search.
Valid values for provider: cpu (default), cuda, coreml.
foo.wav should be of single channel, 16-bit PCM encoded wave file; its
sampling rate can be arbitrary and does not need to be 16kHz.

Please refer to
https://k2-fsa.github.io/sherpa/onnx/pretrained_models/index.html
for a list of pre-trained models to download.
)usage";

  sherpa_onnx::ParseOptions po(kUsageMessage);
  sherpa_onnx::OnlineRecognizerConfig config;
  std::string language;

  float left_padding_second = 0.5;
  float right_padding_second = 0.8;
  int32_t num_run = 1;

  config.Register(&po);
  po.Register("num-run", &num_run,
              "Number of decoding runs with fresh streams and one recognizer. "
              "The average RTF excludes the first run. Must be positive.");
  po.Register("language", &language,
              "Per-stream language hint for prompt-conditioned multilingual "
              "models, e.g., en, fr, ja, or auto. Empty means auto.");

  po.Register("left-padding", &left_padding_second,
              "Number of seconds for left padding");

  po.Register("right-padding", &right_padding_second,
              "Number of seconds for right padding");

  po.Read(argc, argv);
  if (num_run < 1) {
    fprintf(stderr, "--num-run must be positive\n");
    return -1;
  }
  if (po.NumArgs() < 1) {
    po.PrintUsage();
    fprintf(stderr, "Error! Please provide at lease 1 wav file\n");
    SHERPA_ONNX_EXIT(EXIT_FAILURE);
  }

  if (!std::isfinite(left_padding_second) ||
      !std::isfinite(right_padding_second) || left_padding_second < 0 ||
      right_padding_second < 0) {
    fprintf(stderr, "Padding must be finite and non-negative\n");
    return -1;
  }

  fprintf(stderr, "%s\n", config.ToString().c_str());

  if (!config.Validate()) {
    fprintf(stderr, "Errors in config!\n");
    return -1;
  }

  printf("Start to create recognizer\n");
  sherpa_onnx::Timer timer;
  sherpa_onnx::OnlineRecognizer recognizer(config);
  printf("Recognizer created in %.5f s\n", timer.Elapsed());

  double total_rtf = 0;
  for (int32_t run = 0; run < num_run; ++run) {
    std::vector<Stream> ss;

    const auto begin = std::chrono::steady_clock::now();
    double total_duration = 0;

    for (int32_t i = 1; i <= po.NumArgs(); ++i) {
      const std::string wav_filename = po.GetArg(i);
      int32_t sampling_rate = -1;

      bool is_ok = false;
      std::vector<float> samples =
          sherpa_onnx::ReadWave(wav_filename, &sampling_rate, &is_ok);

      if (!is_ok) {
        fprintf(stderr, "Failed to read '%s'\n", wav_filename.c_str());
        return -1;
      }

      const float duration = samples.size() / static_cast<float>(sampling_rate);
      total_duration += duration;

      auto s = recognizer.CreateStream();
      if (!language.empty()) {
        s->SetOption("language", language);
      }

      std::vector<float> left_paddings(
          static_cast<int>(left_padding_second * sampling_rate), 0);
      s->AcceptWaveform(sampling_rate, left_paddings.data(),
                        left_paddings.size());

      s->AcceptWaveform(sampling_rate, samples.data(), samples.size());

      std::vector<float> tail_paddings(
          static_cast<int>(right_padding_second * sampling_rate), 0);
      // Note: We can call AcceptWaveform() multiple times.
      s->AcceptWaveform(sampling_rate, tail_paddings.data(),
                        tail_paddings.size());

      // Call InputFinished() to indicate that no audio samples are available
      s->InputFinished();
      ss.push_back({std::move(s), duration, 0});
    }

    std::vector<sherpa_onnx::OnlineStream *> ready_streams;
    for (;;) {
      ready_streams.clear();
      for (auto &s : ss) {
        const auto p_ss = s.online_stream.get();
        if (recognizer.IsReady(p_ss)) {
          ready_streams.push_back(p_ss);
        } else if (s.elapsed_seconds == 0) {
          const auto end = std::chrono::steady_clock::now();
          const float elapsed_seconds =
              std::chrono::duration_cast<std::chrono::milliseconds>(end - begin)
                  .count() /
              1000.;
          s.elapsed_seconds = elapsed_seconds;
        }
      }

      if (ready_streams.empty()) {
        break;
      }

      recognizer.DecodeStreams(ready_streams.data(), ready_streams.size());
    }

    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - begin)
            .count();
    const double rtf = elapsed / total_duration;
    if (run == 0) {
      fprintf(stderr, "First run RTF: %.3f (%.3f s / %.3f s)\n", rtf, elapsed,
              total_duration);
    } else {
      total_rtf += rtf;
    }

    std::ostringstream os;
    if (num_run > 1) {
      os << "Run " << run + 1 << "/" << num_run << "\n";
    }
    for (int32_t i = 1; i <= po.NumArgs(); ++i) {
      const auto &s = ss[i - 1];
      const float rtf = s.elapsed_seconds / s.duration;

      os << po.GetArg(i) << "\n";
      os << "Number of threads: " << config.model_config.num_threads << ", "
         << std::setprecision(2) << "Elapsed seconds: " << s.elapsed_seconds
         << ", Audio duration (s): " << s.duration
         << ", Real time factor (RTF) = " << s.elapsed_seconds << "/"
         << s.duration << " = " << rtf << "\n";
      const auto r = recognizer.GetResult(s.online_stream.get());
      os << r.text << "\n";
      os << r.AsJsonString() << "\n\n";
    }

    std::cerr << os.str();
  }

  if (num_run > 1) {
    fprintf(stderr, "Average RTF excluding first run (%d runs): %.3f\n",
            num_run - 1, total_rtf / (num_run - 1));
  }

  return 0;
}
