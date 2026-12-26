// sherpa-onnx/csrc/sherpa-onnx-online-speaker-diarization.cc
//
// Copyright (c)  2026  Xiaomi Corporation
// Copyright (c)  2026  Pingfeng Luo

#include <algorithm>
#include <cmath>
#include <exception>
#include <iostream>

#include "sherpa-onnx/csrc/nemotron-diarization.h"
#include "sherpa-onnx/csrc/online-speaker-diarization.h"
#include "sherpa-onnx/csrc/parse-options.h"
#include "sherpa-onnx/csrc/wave-reader.h"

int main(int32_t argc, char *argv[]) try {
  sherpa_onnx::ParseOptions po(R"usage(
Replay a 16 kHz mono WAV file in 20 ms packets for online speaker diarization.

  ./bin/sherpa-onnx-online-speaker-diarization \
    --model=./nemotron-3-diarization.onnx --chunk-size-ms=720 meeting.wav
  )usage");
  sherpa_onnx::OnlineSpeakerDiarizationConfig config;
  config.Register(&po);
  float min_on = 0;
  float min_off = 0;
  po.Register("min-duration-on", &min_on, "Minimum turn duration in seconds");
  po.Register("min-duration-off", &min_off,
              "Merge gaps shorter than this in seconds");
  po.Read(argc, argv);
  if (po.NumArgs() != 1 || !config.Validate() || !std::isfinite(min_on) ||
      !std::isfinite(min_off) || min_on < 0 || min_off < 0) {
    po.PrintUsage();
    return 1;
  }

  sherpa_onnx::OnlineSpeakerDiarization diarizer(config);
  int32_t rate = 0;
  bool ok = false;
  auto samples = sherpa_onnx::ReadWave(po.GetArg(1), &rate, &ok);
  if (!ok || rate != diarizer.SampleRate() || samples.size() > INT32_MAX) {
    std::cerr << "Expected a 16 kHz mono PCM WAV file with at most "
              << INT32_MAX << " samples\n";
    return 1;
  }

  auto stream = diarizer.CreateStream();
  sherpa_onnx::nemotron_diarization::Segments segments;
  auto drain = [&]() {
    while (diarizer.IsReady(stream.get())) {
      diarizer.DecodeStream(stream.get());
      segments.Accept(diarizer.GetResultView(stream.get()).speaker_activity);
    }
  };
  const size_t packet_size = rate / 50;
  for (size_t offset = 0; offset < samples.size(); offset += packet_size) {
    const auto count = std::min(packet_size, samples.size() - offset);
    stream->AcceptWaveform(rate, samples.data() + offset, count);
    drain();
  }
  stream->InputFinished();
  drain();

  auto result = segments.Finish(samples.size(), min_on, min_off);
  for (const auto &turn : result.SortByStartTime()) {
    std::cout << turn.ToString() << "\n";
  }
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << "\n";
  return 1;
}
