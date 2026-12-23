// sherpa-onnx/csrc/sherpa-onnx-vad-microphone.cc
//
// Copyright (c)  2022-2023  Xiaomi Corporation

#include <signal.h>
#include <stdio.h>
#include <stdlib.h>

#include <algorithm>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "portaudio.h"  // NOLINT
#include "sherpa-onnx/csrc/circular-buffer.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/online-stream.h"
#include "sherpa-onnx/csrc/microphone.h"
#include "sherpa-onnx/csrc/resample.h"
#include "sherpa-onnx/csrc/voice-activity-detector.h"
#include "sherpa-onnx/csrc/wave-writer.h"

bool stop = false;
std::mutex mutex;
std::unique_ptr<sherpa_onnx::CircularBuffer> buffer;

static void SaveVadSegments(sherpa_onnx::VoiceActivityDetector *vad,
                            const sherpa_onnx::OnlineStream *vad_stream,
                            int32_t vad_sample_rate, int32_t *index) {
  while (!vad->Empty(vad_stream)) {
    const auto &segment = vad->Front(vad_stream);
    float duration =
        segment.samples.size() / static_cast<float>(vad_sample_rate);
    fprintf(stderr, "Duration: %.3f seconds\n", duration);
    char filename[128];
    snprintf(filename, sizeof(filename), "seg-%d-%.3fs.wav", *index, duration);
    ++*index;
    sherpa_onnx::WriteWave(filename, vad_sample_rate, segment.samples.data(),
                           segment.samples.size());
    fprintf(stderr, "Saved to %s\n", filename);
    fprintf(stderr, "----------\n");
    vad->Pop(vad_stream);
  }
}

static int32_t RecordCallback(const void *input_buffer,
                              void * /*output_buffer*/,
                              unsigned long frames_per_buffer,  // NOLINT
                              const PaStreamCallbackTimeInfo * /*time_info*/,
                              PaStreamCallbackFlags /*status_flags*/,
                              void * /*user_data*/) {
  std::scoped_lock lock(mutex);
  buffer->Push(reinterpret_cast<const float *>(input_buffer),
               frames_per_buffer);

  return stop ? paComplete : paContinue;
}

static void Handler(int32_t /*sig*/) {
  stop = true;
  fprintf(stderr, "\nCaught Ctrl + C. Exiting...\n");
}

int32_t main(int32_t argc, char *argv[]) {
  signal(SIGINT, Handler);

  const char *kUsageMessage = R"usage(
This program shows how to use VAD in sherpa-onnx.

  ./bin/sherpa-onnx-vad-microphone \
    --silero-vad-model=/path/to/silero_vad.onnx \
    --vad-provider=cpu \
    --vad-num-threads=1

Please download silero_vad.onnx from
https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx

For instance, use
wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
)usage";

  sherpa_onnx::ParseOptions po(kUsageMessage);
  sherpa_onnx::VadModelConfig config;

  config.Register(&po);
  po.Read(argc, argv);
  if (po.NumArgs() != 0) {
    po.PrintUsage();
    SHERPA_ONNX_EXIT(EXIT_FAILURE);
  }

  fprintf(stderr, "%s\n", config.ToString().c_str());

  if (!config.Validate()) {
    fprintf(stderr, "Errors in config!\n");
    return -1;
  }

  sherpa_onnx::Microphone mic;

  int32_t device_index = Pa_GetDefaultInputDevice();
  if (device_index == paNoDevice) {
    fprintf(stderr, "No default input device found\n");
    fprintf(stderr, "If you are using Linux, please switch to \n");
    fprintf(stderr, " ./bin/sherpa-onnx-vad-alsa \n");
    SHERPA_ONNX_EXIT(EXIT_FAILURE);
  }

  const char *pDeviceIndex = std::getenv("SHERPA_ONNX_MIC_DEVICE");
  if (pDeviceIndex) {
    fprintf(stderr, "Use specified device: %s\n", pDeviceIndex);
    device_index = atoi(pDeviceIndex);
  }
  mic.PrintDevices(device_index);

  float mic_sample_rate = 16000;
  const char *pSampleRateStr = std::getenv("SHERPA_ONNX_MIC_SAMPLE_RATE");
  if (pSampleRateStr) {
    mic_sample_rate = atof(pSampleRateStr);
    fprintf(stderr, "Use sample rate %f for mic\n", mic_sample_rate);
  }
  buffer = std::make_unique<sherpa_onnx::CircularBuffer>(
      static_cast<int32_t>(mic_sample_rate * 60));

  if (!mic.OpenDevice(device_index, mic_sample_rate, 1, RecordCallback,
                      nullptr)) {
    fprintf(stderr, "Failed to open microphone device %d\n", device_index);
    SHERPA_ONNX_EXIT(EXIT_FAILURE);
  }

  auto vad = std::make_unique<sherpa_onnx::VoiceActivityDetector>(config);
  const int32_t vad_sample_rate = vad->SampleRate();
  auto vad_stream = vad->CreateStream();

  const int32_t input_sample_rate = static_cast<int32_t>(mic_sample_rate);
  // The stream accepts arbitrary chunk sizes and handles model windows.
  float chunk_duration_seconds = 0.1f;
  int32_t chunk_size = std::max<int32_t>(
      1, input_sample_rate * chunk_duration_seconds);
  bool printed = false;

  int32_t k = 0;
  while (!stop) {
    {
      std::scoped_lock lock(mutex);

      while (buffer->Size() >= chunk_size) {
        std::vector<float> samples = buffer->Get(buffer->Head(), chunk_size);
        buffer->Pop(chunk_size);
        vad_stream->AcceptWaveform(input_sample_rate, samples.data(),
                                   samples.size());
        while (vad->IsReady(vad_stream.get())) {
          vad->Process(vad_stream.get());
        }
      }
    }

    if (vad->IsSpeechDetected(vad_stream.get()) && !printed) {
      printed = true;
      fprintf(stderr, "\nDetected speech!\n");
    }
    if (!vad->IsSpeechDetected(vad_stream.get())) {
      printed = false;
    }
    SaveVadSegments(vad.get(), vad_stream.get(), vad_sample_rate, &k);
    Pa_Sleep(100);  // sleep for 100ms
  }

  mic.CloseDevice();
  {
    std::scoped_lock lock(mutex);
    if (buffer->Size() > 0) {
      std::vector<float> samples = buffer->Get(buffer->Head(), buffer->Size());
      buffer->Pop(buffer->Size());
      vad_stream->AcceptWaveform(input_sample_rate, samples.data(),
                                 samples.size());
      while (vad->IsReady(vad_stream.get())) {
        vad->Process(vad_stream.get());
      }
    }
  }
  vad->Flush(vad_stream.get());
  SaveVadSegments(vad.get(), vad_stream.get(), vad_sample_rate, &k);

  return 0;
}
