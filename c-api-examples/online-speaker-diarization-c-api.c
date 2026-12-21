// c-api-examples/online-speaker-diarization-c-api.c
//
// Copyright (c)  2026  Xiaomi Corporation

// This file demonstrates streaming Nemotron 3 speaker diarization with the C
// API. The same loop works for live packets and packets read from a file.

// clang-format off
//
// wget https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-nemotron-3-diarization-int8-2026-12-21.tar.bz2
// tar xvf sherpa-onnx-nemotron-3-diarization-int8-2026-12-21.tar.bz2
// rm sherpa-onnx-nemotron-3-diarization-int8-2026-12-21.tar.bz2
//
// wget https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/0-four-speakers-zh.wav
//
// clang-format on

#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include "sherpa-onnx/c-api/c-api.h"

static int32_t Drain(const SherpaOnnxOnlineSpeakerDiarization *diarizer,
                     const SherpaOnnxOnlineStream *stream, int64_t *num_frames,
                     int64_t *active_frames, uint8_t *active_speakers) {
  int32_t ready = 0;
  while ((ready = SherpaOnnxOnlineSpeakerDiarizationIsReady(diarizer,
                                                            stream)) == 1) {
    SherpaOnnxOnlineSpeakerDiarizationResult result = {0};
    if (!SherpaOnnxOnlineSpeakerDiarizationDecodeStream(diarizer, stream) ||
        !SherpaOnnxOnlineSpeakerDiarizationGetResult(diarizer, stream,
                                                     &result)) {
      return 0;
    }
    if (result.num_speaker_slots != 8 ||
        (result.num_frames > 0 && result.speaker_activity == NULL)) {
      return 0;
    }

    const int32_t bytes_per_frame = (result.num_speaker_slots + 7) / 8;
    for (int32_t i = 0; i < result.num_frames; ++i) {
      const uint8_t mask = result.speaker_activity[i * bytes_per_frame];
      ++*num_frames;
      if (mask != 0) {
        ++*active_frames;
        *active_speakers |= mask;
      }
    }
  }
  return ready == 0;
}

int32_t main() {
  // clang-format off
  const char *model = "./sherpa-onnx-nemotron-3-diarization-int8-2026-12-21/nemotron-3-diarization.int8.onnx";
  // clang-format on
  const char *wav_filename = "./0-four-speakers-zh.wav";

  SherpaOnnxOnlineSpeakerDiarizationConfig config;
  memset(&config, 0, sizeof(config));
  config.model = model;
  config.chunk_size_ms = 240;
  config.num_threads = 2;
  config.provider = "cpu";

  const SherpaOnnxOnlineSpeakerDiarization *diarizer =
      SherpaOnnxCreateOnlineSpeakerDiarization(&config);
  if (diarizer == NULL) {
    fprintf(stderr, "Failed to create online speaker diarization\n");
    return 1;
  }

  const SherpaOnnxWave *wave = SherpaOnnxReadWave(wav_filename);
  if (wave == NULL) {
    fprintf(stderr, "Failed to read %s\n", wav_filename);
    SherpaOnnxDestroyOnlineSpeakerDiarization(diarizer);
    return 1;
  }
  if (wave->sample_rate !=
      SherpaOnnxOnlineSpeakerDiarizationGetSampleRate(diarizer)) {
    fprintf(stderr, "Expected 16 kHz mono audio\n");
    SherpaOnnxFreeWave(wave);
    SherpaOnnxDestroyOnlineSpeakerDiarization(diarizer);
    return 1;
  }

  const SherpaOnnxOnlineStream *stream =
      SherpaOnnxOnlineSpeakerDiarizationCreateStream(diarizer);
  if (stream == NULL) {
    fprintf(stderr, "Failed to create an online stream\n");
    SherpaOnnxFreeWave(wave);
    SherpaOnnxDestroyOnlineSpeakerDiarization(diarizer);
    return 1;
  }

  int64_t num_frames = 0;
  int64_t active_frames = 0;
  uint8_t active_speakers = 0;
  int32_t ok = 1;
  struct timespec start_time;
  struct timespec end_time;
  timespec_get(&start_time, TIME_UTC);
  const int32_t packet_size = wave->sample_rate / 50;
  for (int32_t offset = 0; ok && offset < wave->num_samples;
       offset += packet_size) {
    int32_t count = wave->num_samples - offset;
    if (count > packet_size) {
      count = packet_size;
    }
    SherpaOnnxOnlineStreamAcceptWaveform(stream, wave->sample_rate,
                                         wave->samples + offset, count);
    ok = Drain(diarizer, stream, &num_frames, &active_frames, &active_speakers);
  }

  if (ok) {
    SherpaOnnxOnlineStreamInputFinished(stream);
    ok = Drain(diarizer, stream, &num_frames, &active_frames, &active_speakers);
  }
  timespec_get(&end_time, TIME_UTC);

  if (ok) {
    const double elapsed =
        end_time.tv_sec - start_time.tv_sec +
        (end_time.tv_nsec - start_time.tv_nsec) / 1000000000.0;
    const double audio_duration = (double)wave->num_samples / wave->sample_rate;
    printf("frames=%lld active_frames=%lld speaker_mask=0x%02x\n",
           (long long)num_frames, (long long)active_frames,
           (unsigned)active_speakers);
    printf("Audio duration: %.3f s\n", audio_duration);
    printf("Elapsed seconds: %.3f s\n", elapsed);
    printf("Real time factor (RTF): %.3f / %.3f = %.3f\n", elapsed,
           audio_duration, elapsed / audio_duration);
    ok = num_frames > 0 && active_frames > 0;
  }

  SherpaOnnxDestroyOnlineStream(stream);
  SherpaOnnxFreeWave(wave);
  SherpaOnnxDestroyOnlineSpeakerDiarization(diarizer);
  return ok ? 0 : 1;
}
