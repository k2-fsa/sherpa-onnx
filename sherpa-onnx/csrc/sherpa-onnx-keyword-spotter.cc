// sherpa-onnx/csrc/sherpa-onnx-keyword-spotter.cc
//
// Copyright (c)  2023-2024  Xiaomi Corporation

#include <stdio.h>

#include <chrono>
#include <exception>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/keyword-spotter.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/online-stream.h"
#include "sherpa-onnx/csrc/parse-options.h"
#include "sherpa-onnx/csrc/wave-reader.h"

typedef struct {
  std::unique_ptr<sherpa_onnx::OnlineStream> online_stream;
  std::string filename;
} Stream;

int32_t main(int32_t argc, char *argv[]) try {
  const char *kUsageMessage = R"usage(
Usage:

(1) Streaming transducer

  ./bin/sherpa-onnx-keyword-spotter \
    --tokens=/path/to/tokens.txt \
    --encoder=/path/to/encoder.onnx \
    --decoder=/path/to/decoder.onnx \
    --joiner=/path/to/joiner.onnx \
    --provider=cpu \
    --num-threads=2 \
    --keywords-file=keywords.txt \
    /path/to/foo.wav [bar.wav foobar.wav ...]

Note: It supports decoding multiple files in batches

Default value for num_threads is 2.
Valid values for provider: cpu (default), cuda, coreml, openvino.
foo.wav should be of single channel, 16-bit PCM encoded wave file; its
sampling rate can be arbitrary and does not need to be 16kHz.

Please refer to
https://k2-fsa.github.io/sherpa/onnx/pretrained_models/index.html
for a list of pre-trained models to download.
)usage";

  sherpa_onnx::ParseOptions po(kUsageMessage);
  sherpa_onnx::KeywordSpotterConfig config;

  config.Register(&po);

  po.Read(argc, argv);
  if (po.NumArgs() < 1) {
    po.PrintUsage();
    SHERPA_ONNX_EXIT(EXIT_FAILURE);
  }

  fprintf(stderr, "%s\n", config.ToString().c_str());

  sherpa_onnx::KeywordSpotter keyword_spotter(config);

  if (po.NumArgs() == 1) {
    const std::string wav_filename = po.GetArg(1);

    int32_t sampling_rate = -1;

    bool is_ok = false;
    const std::vector<float> samples =
        sherpa_onnx::ReadWave(wav_filename, &sampling_rate, &is_ok);

    if (!is_ok) {
      fprintf(stderr, "Failed to read '%s'\n", wav_filename.c_str());
      return -1;
    }

    auto begin = std::chrono::steady_clock::now();

    auto s = keyword_spotter.CreateStream();
    s->AcceptWaveform(sampling_rate, samples.data(), samples.size());

    std::vector<float> tail_paddings(static_cast<int>(0.8 * sampling_rate));
    // Note: We can call AcceptWaveform() multiple times.
    s->AcceptWaveform(sampling_rate, tail_paddings.data(),
                      tail_paddings.size());

    s->InputFinished();

    while (keyword_spotter.IsReady(s.get())) {
      keyword_spotter.DecodeStream(s.get());

      auto r = keyword_spotter.GetResult(s.get());
      if (!r.keyword.empty()) {
        keyword_spotter.Reset(s.get());

        fprintf(stderr, "%s\n", wav_filename.c_str());
        fprintf(stdout, "%s\n", r.AsJsonString().c_str());
        fprintf(stderr, "\n");
      }
    }

    auto end = std::chrono::steady_clock::now();

    float duration = samples.size() / static_cast<float>(sampling_rate);

    float elapsed_seconds =
        std::chrono::duration_cast<std::chrono::milliseconds>(end - begin)
            .count() /
        1000.;
    float rtf = elapsed_seconds / duration;
    fprintf(stderr, "Number of threads: %d\n", config.model_config.num_threads);
    fprintf(stderr, "Audio duration: %.3f s\n", duration);
    fprintf(stderr, "Elapsed seconds: %.3f\n", elapsed_seconds);
    fprintf(stderr, "RTF = %.3f/%.3f = %.3f\n", elapsed_seconds, duration, rtf);

  } else {
    std::vector<Stream> ss;

    for (int32_t i = 1; i <= po.NumArgs(); ++i) {
      const std::string wav_filename = po.GetArg(i);
      int32_t sampling_rate = -1;

      bool is_ok = false;
      const std::vector<float> samples =
          sherpa_onnx::ReadWave(wav_filename, &sampling_rate, &is_ok);

      if (!is_ok) {
        fprintf(stderr, "Failed to read '%s'\n", wav_filename.c_str());
        return -1;
      }

      auto s = keyword_spotter.CreateStream();
      s->AcceptWaveform(sampling_rate, samples.data(), samples.size());

      std::vector<float> tail_paddings(static_cast<int>(0.8 * sampling_rate));
      // Note: We can call AcceptWaveform() multiple times.
      s->AcceptWaveform(sampling_rate, tail_paddings.data(),
                        tail_paddings.size());

      // Call InputFinished() to indicate that no audio samples are available
      s->InputFinished();
      ss.push_back({std::move(s), wav_filename});
    }

    std::vector<sherpa_onnx::OnlineStream *> ready_streams;
    for (;;) {
      ready_streams.clear();
      for (auto &s : ss) {
        const auto p_ss = s.online_stream.get();
        if (keyword_spotter.IsReady(p_ss)) {
          ready_streams.push_back(p_ss);
        }
        std::ostringstream os;
        const auto r = keyword_spotter.GetResult(p_ss);
        if (!r.keyword.empty()) {
          os << s.filename << "\n";
          fprintf(stderr, "%s", os.str().c_str());
          fprintf(stdout, "%s\n", r.AsJsonString().c_str());
          fprintf(stderr, "\n");
        }
      }

      if (ready_streams.empty()) {
        break;
      }
      keyword_spotter.DecodeStreams(ready_streams.data(), ready_streams.size());
    }
  }
  return 0;
} catch (const std::exception &e) {
  fprintf(stderr, "%s\n", e.what());
  return 1;
}
