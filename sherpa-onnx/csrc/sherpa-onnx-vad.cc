// sherpa-onnx/csrc/sherpa-onnx-vad.cc
//
// Copyright (c)  2025  Xiaomi Corporation

#include <stdio.h>
#include <stdlib.h>

#include <algorithm>
#include <iomanip>
#include <memory>
#include <string>
#include <vector>

#include "sherpa-onnx/csrc/voice-activity-detector.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/online-stream.h"
#include "sherpa-onnx/csrc/wave-reader.h"
#include "sherpa-onnx/csrc/wave-writer.h"

static void DrainVadSegments(
    sherpa_onnx::VoiceActivityDetector *vad,
    const sherpa_onnx::OnlineStream *stream, int32_t vad_sample_rate,
    std::vector<float> *samples_without_silence) {
  while (!vad->Empty(stream)) {
    const auto &segment = vad->Front(stream);
    double start_time = segment.start / static_cast<double>(vad_sample_rate);
    double end_time = start_time + segment.samples.size() /
                                       static_cast<double>(vad_sample_rate);
    fprintf(stderr, "%.3f -- %.3f\n", start_time, end_time);
    samples_without_silence->insert(samples_without_silence->end(),
                                    segment.samples.begin(),
                                    segment.samples.end());
    vad->Pop(stream);
  }
}

int32_t main(int32_t argc, char *argv[]) {
  const char *kUsageMessage = R"usage(
This program shows how to use VAD in sherpa-onnx
to remove silences from a file.

  ./bin/sherpa-onnx-vad \
    --silero-vad-model=/path/to/silero_vad.onnx \
    /path/to/input.wav
    /path/to/output.wav

Please download silero_vad.onnx from
https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx

For instance, use
wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx

Input audio may use any sample rate supported by the audio reader. The VAD
stream resamples it to the rate required by the loaded model.
)usage";

  sherpa_onnx::ParseOptions po(kUsageMessage);
  sherpa_onnx::VadModelConfig config;

  config.Register(&po);
  po.Read(argc, argv);
  if (po.NumArgs() != 2) {
    fprintf(
        stderr,
        "Please provide only 2 argument2: the input wav and the output wav\n");
    po.PrintUsage();
    SHERPA_ONNX_EXIT(EXIT_FAILURE);
  }

  fprintf(stderr, "%s\n", config.ToString().c_str());

  if (!config.Validate()) {
    fprintf(stderr, "Errors in config!\n");
    return -1;
  }

  std::string wav_filename = po.GetArg(1);
  int32_t sampling_rate = -1;

  bool is_ok = false;
  std::vector<float> samples =
      sherpa_onnx::ReadWave(wav_filename, &sampling_rate, &is_ok);

  if (!is_ok) {
    fprintf(stderr, "Failed to read '%s'\n", wav_filename.c_str());
    return -1;
  }

  auto vad = std::make_unique<sherpa_onnx::VoiceActivityDetector>(config);
  int32_t vad_sample_rate = vad->SampleRate();
  auto stream = vad->CreateStream();
  // The stream accepts arbitrary chunk sizes and handles model windows.
  float chunk_duration_seconds = 0.1f;
  int32_t chunk_size = std::max<int32_t>(
      1, sampling_rate * chunk_duration_seconds);
  int32_t i = 0;
  std::vector<float> samples_without_silence;
  while (i < samples.size()) {
    int32_t n = std::min<int32_t>(chunk_size, samples.size() - i);
    stream->AcceptWaveform(sampling_rate, samples.data() + i, n);
    i += n;
    while (vad->IsReady(stream.get())) {
      vad->Process(stream.get());
    }
    DrainVadSegments(vad.get(), stream.get(), vad_sample_rate,
                     &samples_without_silence);
  }
  vad->Flush(stream.get());
  DrainVadSegments(vad.get(), stream.get(), vad_sample_rate,
                   &samples_without_silence);

  std::string output_wave = po.GetArg(2);
  if (!sherpa_onnx::WriteWave(output_wave, vad_sample_rate,
                              samples_without_silence.data(),
                              samples_without_silence.size())) {
    fprintf(stderr, "Failed to save to '%s'\n", output_wave.c_str());
    return -1;
  }

  fprintf(stderr, "Saved to %s\n", output_wave.c_str());

  return 0;
}
