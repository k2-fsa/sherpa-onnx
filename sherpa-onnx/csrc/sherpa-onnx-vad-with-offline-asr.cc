// sherpa-onnx/csrc/sherpa-onnx-vad-with-offline-asr.cc
//
// Copyright (c)  2025  Xiaomi Corporation

#include <stdio.h>

#include <algorithm>
#include <chrono>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/offline-recognizer.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/online-stream.h"
#include "sherpa-onnx/csrc/parse-options.h"
#include "sherpa-onnx/csrc/resample.h"
#include "sherpa-onnx/csrc/voice-activity-detector.h"
#include "sherpa-onnx/csrc/wave-reader.h"

static void DrainVadSegments(
    sherpa_onnx::VoiceActivityDetector *vad,
    const sherpa_onnx::OnlineStream *vad_stream,
    sherpa_onnx::OfflineRecognizer *recognizer, int32_t vad_sample_rate,
    const std::string &mode) {
  while (!vad->Empty(vad_stream)) {
    const auto &segment = vad->Front(vad_stream);
    const double duration =
        segment.samples.size() / static_cast<double>(vad_sample_rate);
    const double start_time =
        segment.start / static_cast<double>(vad_sample_rate);
    const double end_time = start_time + duration;
    if (duration >= 0.1) {
      auto stream = recognizer->CreateStream();
      if (!mode.empty()) {
        stream->SetOption("mode", mode);
      }

      if (vad_sample_rate == 16000) {
        stream->AcceptWaveform(16000, segment.samples.data(),
                              segment.samples.size());
      } else {
        const float min_freq = std::min<int32_t>(vad_sample_rate, 16000);
        const float lowpass_cutoff = 0.99 * 0.5 * min_freq;
        sherpa_onnx::LinearResample resampler(vad_sample_rate, 16000,
                                               lowpass_cutoff, 6);
        std::vector<float> asr_samples;
        resampler.Resample(segment.samples.data(), segment.samples.size(), true,
                           &asr_samples);
        stream->AcceptWaveform(16000, asr_samples.data(), asr_samples.size());
      }
      recognizer->DecodeStream(stream.get());
      const auto &result = stream->GetResult();
      if (!result.text.empty()) {
        fprintf(stderr, "%.3f -- %.3f: %s\n", start_time, end_time,
                result.text.c_str());
      }
    }
    vad->Pop(vad_stream);
  }
}

int main(int32_t argc, char *argv[]) {
  const char *kUsageMessage = R"usage(
Speech recognition using VAD + non-streaming models with sherpa-onnx.

Usage:

Note you can download silero_vad.onnx using

wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx

(0) FireRedAsr

See https://k2-fsa.github.io/sherpa/onnx/FireRedAsr/pretrained.html

  ./bin/sherpa-onnx-vad-with-offline-asr \
    --tokens=./sherpa-onnx-fire-red-asr-large-zh_en-2025-02-16/tokens.txt \
    --fire-red-asr-encoder=./sherpa-onnx-fire-red-asr-large-zh_en-2025-02-16/encoder.int8.onnx \
    --fire-red-asr-decoder=./sherpa-onnx-fire-red-asr-large-zh_en-2025-02-16/decoder.int8.onnx \
    --num-threads=1 \
    --silero-vad-model=/path/to/silero_vad.onnx \
    /path/to/foo.wav

(1) Transducer from icefall

See https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-transducer/index.html

  ./bin/sherpa-onnx-vad-with-offline-asr \
    --silero-vad-model=/path/to/silero_vad.onnx \
    --tokens=/path/to/tokens.txt \
    --encoder=/path/to/encoder.onnx \
    --decoder=/path/to/decoder.onnx \
    --joiner=/path/to/joiner.onnx \
    --num-threads=1 \
    --decoding-method=greedy_search \
    /path/to/foo.wav

(1a) Haas-ja-v1.5 with intended transcription

Download the model from the asr-models release:

https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models

  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-haas-ja-v1.5-int8.tar.bz2
  tar xvf sherpa-onnx-nemo-haas-ja-v1.5-int8.tar.bz2

Keep encoder.int8.weights next to encoder.int8.onnx; the encoder uses external data.

  ./bin/sherpa-onnx-vad-with-offline-asr \
    --silero-vad-model=/path/to/silero_vad.onnx \
    --encoder=./sherpa-onnx-nemo-haas-ja-v1.5-int8/encoder.int8.onnx \
    --decoder=./sherpa-onnx-nemo-haas-ja-v1.5-int8/decoder.int8.onnx \
    --joiner=./sherpa-onnx-nemo-haas-ja-v1.5-int8/joiner.int8.onnx \
    --tokens=./sherpa-onnx-nemo-haas-ja-v1.5-int8/tokens.txt \
    --model-type=nemo_transducer \
    --mode=intended \
    ./sherpa-onnx-nemo-haas-ja-v1.5-int8/test_wavs/ja2.wav

Omit --mode or use --mode=verbatim to keep the default verbatim output.


(2) Paraformer from FunASR

See https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-paraformer/index.html

  ./bin/sherpa-onnx-vad-with-offline-asr \
    --silero-vad-model=/path/to/silero_vad.onnx \
    --tokens=/path/to/tokens.txt \
    --paraformer=/path/to/model.onnx \
    --num-threads=1 \
    --decoding-method=greedy_search \
    /path/to/foo.wav

(3) Moonshine models

See https://k2-fsa.github.io/sherpa/onnx/moonshine/index.html

  ./bin/sherpa-onnx-vad-with-offline-asr \
    --silero-vad-model=/path/to/silero_vad.onnx \
    --moonshine-preprocessor=/Users/fangjun/open-source/sherpa-onnx/scripts/moonshine/preprocess.onnx \
    --moonshine-encoder=/Users/fangjun/open-source/sherpa-onnx/scripts/moonshine/encode.int8.onnx \
    --moonshine-uncached-decoder=/Users/fangjun/open-source/sherpa-onnx/scripts/moonshine/uncached_decode.int8.onnx \
    --moonshine-cached-decoder=/Users/fangjun/open-source/sherpa-onnx/scripts/moonshine/cached_decode.int8.onnx \
    --tokens=/Users/fangjun/open-source/sherpa-onnx/scripts/moonshine/tokens.txt \
    --num-threads=1 \
    /path/to/foo.wav

(4) Whisper models

See https://k2-fsa.github.io/sherpa/onnx/pretrained_models/whisper/tiny.en.html

  ./bin/sherpa-onnx-vad-with-offline-asr \
    --silero-vad-model=/path/to/silero_vad.onnx \
    --whisper-encoder=./sherpa-onnx-whisper-base.en/base.en-encoder.int8.onnx \
    --whisper-decoder=./sherpa-onnx-whisper-base.en/base.en-decoder.int8.onnx \
    --tokens=./sherpa-onnx-whisper-base.en/base.en-tokens.txt \
    --num-threads=1 \
    /path/to/foo.wav

(5) NeMo CTC models

See https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-ctc/index.html

  ./bin/sherpa-onnx-vad-with-offline-asr \
    --silero-vad-model=/path/to/silero_vad.onnx \
    --tokens=./sherpa-onnx-nemo-ctc-en-conformer-medium/tokens.txt \
    --nemo-ctc-model=./sherpa-onnx-nemo-ctc-en-conformer-medium/model.onnx \
    --num-threads=2 \
    --decoding-method=greedy_search \
    --debug=false \
    ./sherpa-onnx-nemo-ctc-en-conformer-medium/test_wavs/0.wav

(6) TDNN CTC model for the yesno recipe from icefall

See https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-ctc/yesno/index.html

  ./bin/sherpa-onnx-vad-with-offline-asr \
    --silero-vad-model=/path/to/silero_vad.onnx \
    --sample-rate=8000 \
    --feat-dim=23 \
    --tokens=./sherpa-onnx-tdnn-yesno/tokens.txt \
    --tdnn-model=./sherpa-onnx-tdnn-yesno/model-epoch-14-avg-2.onnx \
    ./sherpa-onnx-tdnn-yesno/test_wavs/0_0_0_1_0_0_0_1.wav

(7) FunASR-nano models

See https://github.com/FunAudioLLM/Fun-ASR-Nano-2512

  ./bin/sherpa-onnx-vad-with-offline-asr \
    --silero-vad-model=/path/to/silero_vad.onnx \
    --funasr-nano-encoder-adaptor=/path/to/encoder_adaptor.onnx \
    --funasr-nano-llm=/path/to/llm.onnx \
    --funasr-nano-tokenizer=/path/to/Qwen3-0.6B \
    --funasr-nano-embedding=/path/to/embedding.onnx \
    [--funasr-nano-user-prompt="Transcription:"] \
    [--funasr-nano-max-new-tokens=512] \
    [--funasr-nano-temperature=1e-6] \
    [--funasr-nano-top-p=0.8] \
    --num-threads=4 \
    /path/to/foo.wav

The input wav should be of single channel, 16-bit PCM encoded wave file; its
sampling rate can be arbitrary and does not need to be 16kHz.

Please refer to
https://k2-fsa.github.io/sherpa/onnx/pretrained_models/index.html
for a list of pre-trained models to download.
)usage";

  sherpa_onnx::ParseOptions po(kUsageMessage);
  sherpa_onnx::OfflineRecognizerConfig asr_config;
  asr_config.Register(&po);

  std::string mode;
  po.Register("mode", &mode,
              "Per-stream mode for mode-aware NeMo decoders, such as "
              "Haas-ja-v1.5. Use verbatim (default) or intended.");

  sherpa_onnx::VadModelConfig vad_config;
  vad_config.Register(&po);

  po.Read(argc, argv);
  if (po.NumArgs() != 1) {
    fprintf(stderr, "Error: Please provide at only 1 wave file. Given: %d\n\n",
            po.NumArgs());
    po.PrintUsage();
    SHERPA_ONNX_EXIT(EXIT_FAILURE);
  }

  fprintf(stderr, "%s\n", vad_config.ToString().c_str());
  fprintf(stderr, "%s\n", asr_config.ToString().c_str());

  if (!vad_config.Validate()) {
    fprintf(stderr, "Errors in vad_config!\n");
    return -1;
  }

  if (!asr_config.Validate()) {
    fprintf(stderr, "Errors in ASR config!\n");
    return -1;
  }

  fprintf(stderr, "Creating recognizer ...\n");
  sherpa_onnx::OfflineRecognizer recognizer(asr_config);
  fprintf(stderr, "Recognizer created!\n");

  auto vad = std::make_unique<sherpa_onnx::VoiceActivityDetector>(vad_config);

  fprintf(stderr, "Started\n");
  const auto begin = std::chrono::steady_clock::now();

  std::string wave_filename = po.GetArg(1);
  fprintf(stderr, "Reading: %s\n", wave_filename.c_str());
  int32_t sampling_rate = -1;
  bool is_ok = false;
  auto samples = sherpa_onnx::ReadWave(wave_filename, &sampling_rate, &is_ok);
  if (!is_ok) {
    fprintf(stderr, "Failed to read '%s'\n", wave_filename.c_str());
    return -1;
  }

  const float audio_duration =
      samples.size() / static_cast<float>(sampling_rate);
  const int32_t vad_sample_rate = vad->SampleRate();
  auto vad_stream = vad->CreateStream();
  fprintf(stderr, "Started!\n");
  // The stream accepts arbitrary chunk sizes and handles model windows.
  float chunk_duration_seconds = 0.1f;
  int32_t chunk_size = std::max<int32_t>(
      1, sampling_rate * chunk_duration_seconds);
  int32_t i = 0;
  while (i < samples.size()) {
    int32_t n = std::min<int32_t>(chunk_size, samples.size() - i);
    vad_stream->AcceptWaveform(sampling_rate, samples.data() + i, n);
    i += n;
    while (vad->IsReady(vad_stream.get())) {
      vad->Process(vad_stream.get());
    }
    DrainVadSegments(vad.get(), vad_stream.get(), &recognizer, vad_sample_rate,
                     mode);
  }
  vad->Flush(vad_stream.get());
  DrainVadSegments(vad.get(), vad_stream.get(), &recognizer, vad_sample_rate,
                   mode);

  const auto end = std::chrono::steady_clock::now();

  float elapsed_seconds =
      std::chrono::duration_cast<std::chrono::milliseconds>(end - begin)
          .count() /
      1000.;

  fprintf(stderr, "num threads: %d\n", asr_config.model_config.num_threads);
  fprintf(stderr, "decoding method: %s\n", asr_config.decoding_method.c_str());
  if (!mode.empty()) {
    fprintf(stderr, "mode: %s\n", mode.c_str());
  }
  if (asr_config.decoding_method == "modified_beam_search") {
    fprintf(stderr, "max active paths: %d\n", asr_config.max_active_paths);
  }

  float duration = audio_duration;
  fprintf(stderr, "Elapsed seconds: %.3f s\n", elapsed_seconds);
  float rtf = elapsed_seconds / duration;
  fprintf(stderr, "Real time factor (RTF): %.3f / %.3f = %.3f\n",
          elapsed_seconds, duration, rtf);

  return 0;
}
