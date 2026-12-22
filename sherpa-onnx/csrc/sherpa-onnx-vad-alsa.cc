// sherpa-onnx/csrc/sherpa-onnx-vad-alsa.cc
//
// Copyright (c)  2024  Xiaomi Corporation

#include <signal.h>
#include <stdio.h>
#include <stdlib.h>

#include <algorithm>
#include <iomanip>
#include <memory>
#include <string>
#include <vector>

#include "sherpa-onnx/csrc/alsa.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/online-stream.h"
#include "sherpa-onnx/csrc/voice-activity-detector.h"
#include "sherpa-onnx/csrc/wave-writer.h"

bool stop = false;
static void SaveSegments(sherpa_onnx::VoiceActivityDetector *vad,
                         const sherpa_onnx::OnlineStream *vad_stream,
                         int32_t vad_sample_rate, int32_t *index) {
  while (!vad->Empty(vad_stream)) {
    const auto &segment = vad->Front(vad_stream);
    float duration =
        segment.samples.size() / static_cast<float>(vad_sample_rate);
    fprintf(stderr, "Duration: %.3f seconds\n", duration);

    std::ostringstream os;
    os << "seg-" << *index << "-" << std::fixed << std::setprecision(3)
       << duration << "s.wav";
    ++*index;
    sherpa_onnx::WriteWave(os.str(), vad_sample_rate, segment.samples.data(),
                           segment.samples.size());
    fprintf(stderr, "Saved to %s\n", os.str().c_str());
    fprintf(stderr, "----------\n");
    vad->Pop(vad_stream);
  }
}

static void Handler(int32_t sig) {
  stop = true;
  fprintf(stderr, "\nCaught Ctrl + C. Exiting...\n");
}

int32_t main(int32_t argc, char *argv[]) {
  signal(SIGINT, Handler);

  const char *kUsageMessage = R"usage(
This program shows how to use VAD in sherpa-onnx.

  ./bin/sherpa-onnx-vad-alsa \
    --silero-vad-model=/path/to/silero_vad.onnx \
    device_name

Please download silero_vad.onnx from
https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx

For instance, use
wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx

The device name specifies which microphone to use in case there are several
on your system. You can use

  arecord -l

to find all available microphones on your computer. For instance, if it outputs

**** List of CAPTURE Hardware Devices ****
card 3: UACDemoV10 [UACDemoV1.0], device 0: USB Audio [USB Audio]
  Subdevices: 1/1
  Subdevice #0: subdevice #0

and if you want to select card 3 and device 0 on that card, please use:

  plughw:3,0

as the device_name.
)usage";

  sherpa_onnx::ParseOptions po(kUsageMessage);
  sherpa_onnx::VadModelConfig config;

  config.Register(&po);
  po.Read(argc, argv);
  if (po.NumArgs() != 1) {
    fprintf(stderr, "Please provide only 1 argument: the device name\n");
    po.PrintUsage();
    SHERPA_ONNX_EXIT(EXIT_FAILURE);
  }

  fprintf(stderr, "%s\n", config.ToString().c_str());

  if (!config.Validate()) {
    fprintf(stderr, "Errors in config!\n");
    return -1;
  }

  std::string device_name = po.GetArg(1);
  sherpa_onnx::Alsa alsa(device_name.c_str());
  fprintf(stderr, "Use recording device: %s\n", device_name.c_str());

  int32_t sample_rate = 16000;

  if (alsa.GetExpectedSampleRate() != sample_rate) {
    fprintf(stderr, "sample rate: %d != %d\n", alsa.GetExpectedSampleRate(),
            sample_rate);
    SHERPA_ONNX_EXIT(-1);
  }

  auto vad = std::make_unique<sherpa_onnx::VoiceActivityDetector>(config);
  const int32_t vad_sample_rate = vad->SampleRate();
  auto vad_stream = vad->CreateStream();

  fprintf(stderr, "Started. Please speak\n");

  // The stream accepts arbitrary chunk sizes and handles model windows.
  float chunk_duration_seconds = 0.1f;
  int32_t chunk_size = sample_rate * chunk_duration_seconds;
  bool printed = false;

  int32_t k = 0;
  while (!stop) {
    const std::vector<float> &samples = alsa.Read(chunk_size);

    vad_stream->AcceptWaveform(sample_rate, samples.data(), samples.size());
    while (vad->IsReady(vad_stream.get())) {
      vad->Process(vad_stream.get());
    }

    if (vad->IsSpeechDetected(vad_stream.get()) && !printed) {
      printed = true;
      fprintf(stderr, "\nDetected speech!\n");
    }
    if (!vad->IsSpeechDetected(vad_stream.get())) {
      printed = false;
    }

    SaveSegments(vad.get(), vad_stream.get(), vad_sample_rate, &k);
  }

  vad->Flush(vad_stream.get());
  SaveSegments(vad.get(), vad_stream.get(), vad_sample_rate, &k);

  return 0;
}
