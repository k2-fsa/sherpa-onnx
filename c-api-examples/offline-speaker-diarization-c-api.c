// c-api-examples/offline-speaker-diarization-c-api.c
//
// Copyright (c)  2024  Xiaomi Corporation

//
// This file demonstrates how to implement speaker diarization with
// sherpa-onnx's C API.

// clang-format off
/*
Usage:

Step 1: Download a speaker segmentation model

Please visit https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-segmentation-models
for a list of available models. The following is an example

  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2
  tar xvf sherpa-onnx-pyannote-segmentation-3-0.tar.bz2
  rm sherpa-onnx-pyannote-segmentation-3-0.tar.bz2

Step 2: Download a speaker embedding extractor model

Please visit https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models
for a list of available models. The following is an example

  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx

Step 3. Download test wave files

Please visit https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-segmentation-models
for a list of available test wave files. The following is an example

  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/0-four-speakers-zh.wav

Step 4. Run it

 */
// clang-format on

#include <stdio.h>
#include <string.h>

#include "sherpa-onnx/c-api/c-api.h"

static int32_t ProgressCallback(int32_t num_processed_chunks,
                                int32_t num_total_chunks, void *arg) {
  float progress = 100.0 * num_processed_chunks / num_total_chunks;
  fprintf(stderr, "progress %.2f%%\n", progress);

  // return 0 to continue
  // return non-zero to stop
  return 0;
}

typedef struct StreamProgress {
  int32_t calls;
  int32_t done;
  int32_t total;
} StreamProgress;

static int32_t RecordProgress(int32_t done, int32_t total, void *arg) {
  StreamProgress *progress = (StreamProgress *)arg;
  ++progress->calls;
  progress->done = done;
  progress->total = total;
  return 0;
}

static int IsFullProgress(StreamProgress progress) {
  return progress.calls > 1 && progress.done == progress.total;
}

static int IsReuseProgress(StreamProgress progress) {
  return progress.calls == 1 && progress.done == 1 && progress.total == 1;
}

static int SameSegments(const SherpaOnnxOfflineSpeakerDiarizationResult *a,
                        const SherpaOnnxOfflineSpeakerDiarizationResult *b) {
  if (!a || !b) {
    return 0;
  }

  int32_t n = SherpaOnnxOfflineSpeakerDiarizationResultGetNumSegments(a);
  if (n != SherpaOnnxOfflineSpeakerDiarizationResultGetNumSegments(b)) {
    return 0;
  }
  if (n == 0) {
    return 1;
  }

  const SherpaOnnxOfflineSpeakerDiarizationSegment *left =
      SherpaOnnxOfflineSpeakerDiarizationResultSortByStartTime(a);
  const SherpaOnnxOfflineSpeakerDiarizationSegment *right =
      SherpaOnnxOfflineSpeakerDiarizationResultSortByStartTime(b);
  int equal = 1;
  for (int32_t i = 0; i < n && equal; ++i) {
    equal = left[i].start == right[i].start && left[i].end == right[i].end &&
            left[i].speaker == right[i].speaker &&
            left[i].confidence == right[i].confidence;
  }
  SherpaOnnxOfflineSpeakerDiarizationDestroySegment(left);
  SherpaOnnxOfflineSpeakerDiarizationDestroySegment(right);
  return equal;
}

static int MatchesFreshStream(
    const SherpaOnnxOfflineSpeakerDiarization *sd, const SherpaOnnxWave *wave,
    const SherpaOnnxOfflineSpeakerDiarizationResult *result,
    const char *window_shift_ratio, const char *min_duration_off,
    int32_t append_samples) {
  const SherpaOnnxOfflineStream *fresh =
      SherpaOnnxOfflineSpeakerDiarizationCreateOfflineStream(sd);
  if (!fresh) {
    return 0;
  }

  if (window_shift_ratio) {
    SherpaOnnxOfflineStreamSetOption(fresh, "window_shift_ratio",
                                    window_shift_ratio);
  }
  if (min_duration_off) {
    SherpaOnnxOfflineStreamSetOption(fresh, "min_duration_off",
                                    min_duration_off);
  }
  SherpaOnnxAcceptWaveformOffline(fresh, wave->sample_rate, wave->samples,
                                  wave->num_samples);
  if (append_samples > 0) {
    SherpaOnnxAcceptWaveformOffline(fresh, wave->sample_rate, wave->samples,
                                    append_samples);
  }

  const SherpaOnnxOfflineSpeakerDiarizationResult *expected =
      SherpaOnnxOfflineSpeakerDiarizationProcessStream(sd, fresh);
  int equal = SameSegments(result, expected);
  SherpaOnnxOfflineSpeakerDiarizationDestroyResult(expected);
  SherpaOnnxDestroyOfflineStream(fresh);
  return equal;
}

// The C API CI job runs this example with a four-speaker recording.
static int CheckStreamProcessing(
    const SherpaOnnxOfflineSpeakerDiarization *sd,
    SherpaOnnxOfflineSpeakerDiarizationConfig config,
    const SherpaOnnxWave *wave) {
  const SherpaOnnxOfflineStream *stream =
      SherpaOnnxOfflineSpeakerDiarizationCreateOfflineStream(sd);
  if (!stream) {
    return 0;
  }

  int32_t num_clusters = config.clustering.num_clusters;
  config.clustering.num_clusters = -1;
  config.clustering.threshold = 0.9f;
  config.clustering.compute_confidence = 1;
  SherpaOnnxOfflineSpeakerDiarizationSetConfig(sd, &config);

  SherpaOnnxAcceptWaveformOffline(stream, wave->sample_rate, wave->samples,
                                  wave->num_samples);

  // By default, changing the threshold still runs both models.
  const SherpaOnnxOfflineSpeakerDiarizationResult *first =
      SherpaOnnxOfflineSpeakerDiarizationProcessStream(sd, stream);
  SherpaOnnxOfflineStreamSetOption(stream, "cluster_threshold", "0.80");
  StreamProgress uncached_progress = {0};
  const SherpaOnnxOfflineSpeakerDiarizationResult *uncached =
      SherpaOnnxOfflineSpeakerDiarizationProcessStreamWithCallback(
          sd, stream, RecordProgress, &uncached_progress);

  SherpaOnnxOfflineStreamSetOption(stream, "enable_cache", "1");
  SherpaOnnxOfflineStreamSetOption(stream, "cluster_threshold", "0.90");
  StreamProgress initial_progress = {0};
  const SherpaOnnxOfflineSpeakerDiarizationResult *initial =
      SherpaOnnxOfflineSpeakerDiarizationProcessStreamWithCallback(
          sd, stream, RecordProgress, &initial_progress);

  SherpaOnnxOfflineStreamSetOption(stream, "cluster_threshold", "0.80");
  StreamProgress reuse_progress = {0};
  const SherpaOnnxOfflineSpeakerDiarizationResult *reused =
      SherpaOnnxOfflineSpeakerDiarizationProcessStreamWithCallback(
          sd, stream, RecordProgress, &reuse_progress);

  config.clustering.threshold = 0.8f;
  SherpaOnnxOfflineSpeakerDiarizationSetConfig(sd, &config);
  int uncached_matches = MatchesFreshStream(sd, wave, uncached, NULL, NULL, 0);
  int reuse_matches = MatchesFreshStream(sd, wave, reused, NULL, NULL, 0);
  SherpaOnnxOfflineStreamSetOption(stream, "cluster_threshold", "nan");
  const SherpaOnnxOfflineSpeakerDiarizationResult *fallback =
      SherpaOnnxOfflineSpeakerDiarizationProcessStream(sd, stream);

  config.clustering.num_clusters = num_clusters;
  SherpaOnnxOfflineSpeakerDiarizationSetConfig(sd, &config);
  // With a fixed cluster count, the threshold override should have no effect.
  SherpaOnnxOfflineStreamSetOption(stream, "cluster_threshold", "2");
  StreamProgress fixed_progress = {0};
  const SherpaOnnxOfflineSpeakerDiarizationResult *fixed =
      SherpaOnnxOfflineSpeakerDiarizationProcessStreamWithCallback(
          sd, stream, RecordProgress, &fixed_progress);
  int fixed_matches = MatchesFreshStream(sd, wave, fixed, NULL, NULL, 0);

  config.clustering.num_clusters = -1;
  SherpaOnnxOfflineSpeakerDiarizationSetConfig(sd, &config);
  SherpaOnnxOfflineStreamSetOption(stream, "cluster_threshold", "0.80");
  SherpaOnnxOfflineStreamSetOption(stream, "window_shift_ratio", "0.5");
  StreamProgress shifted_progress = {0};
  const SherpaOnnxOfflineSpeakerDiarizationResult *shifted =
      SherpaOnnxOfflineSpeakerDiarizationProcessStreamWithCallback(
          sd, stream, RecordProgress, &shifted_progress);
  int shifted_matches = MatchesFreshStream(sd, wave, shifted, "0.5", NULL, 0);

  SherpaOnnxOfflineStreamSetOption(stream, "min_duration_off", "0.8");
  StreamProgress duration_progress = {0};
  const SherpaOnnxOfflineSpeakerDiarizationResult *duration =
      SherpaOnnxOfflineSpeakerDiarizationProcessStreamWithCallback(
          sd, stream, RecordProgress, &duration_progress);
  int duration_matches =
      MatchesFreshStream(sd, wave, duration, "0.5", "0.8", 0);

  int32_t append_samples = wave->sample_rate;
  if (append_samples > wave->num_samples) {
    append_samples = wave->num_samples;
  }
  SherpaOnnxAcceptWaveformOffline(stream, wave->sample_rate, wave->samples,
                                  append_samples);
  StreamProgress appended_progress = {0};
  const SherpaOnnxOfflineSpeakerDiarizationResult *appended =
      SherpaOnnxOfflineSpeakerDiarizationProcessStreamWithCallback(
          sd, stream, RecordProgress, &appended_progress);
  int append_matches =
      MatchesFreshStream(sd, wave, appended, "0.5", "0.8", append_samples);

  int ok = first && IsFullProgress(uncached_progress) && uncached_matches &&
           initial && IsFullProgress(initial_progress) && reuse_matches &&
           IsReuseProgress(reuse_progress) && SameSegments(fallback, reused) &&
           fixed_matches && IsReuseProgress(fixed_progress) &&
           shifted_matches && IsFullProgress(shifted_progress) &&
           duration_matches && IsFullProgress(duration_progress) &&
           append_matches && IsFullProgress(appended_progress);
  fprintf(stderr, "Diarization stream re-clustering: %s\n",
          ok ? "passed" : "failed");

  SherpaOnnxOfflineSpeakerDiarizationDestroyResult(first);
  SherpaOnnxOfflineSpeakerDiarizationDestroyResult(uncached);
  SherpaOnnxOfflineSpeakerDiarizationDestroyResult(initial);
  SherpaOnnxOfflineSpeakerDiarizationDestroyResult(reused);
  SherpaOnnxOfflineSpeakerDiarizationDestroyResult(fallback);
  SherpaOnnxOfflineSpeakerDiarizationDestroyResult(fixed);
  SherpaOnnxOfflineSpeakerDiarizationDestroyResult(shifted);
  SherpaOnnxOfflineSpeakerDiarizationDestroyResult(duration);
  SherpaOnnxOfflineSpeakerDiarizationDestroyResult(appended);
  SherpaOnnxDestroyOfflineStream(stream);
  return ok;
}

int main() {
  // Please see the comments at the start of this file for how to download
  // the .onnx file and .wav files below
  const char *segmentation_model =
      "./sherpa-onnx-pyannote-segmentation-3-0/model.onnx";

  const char *embedding_extractor_model =
      "./3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx";

  const char *wav_filename = "./0-four-speakers-zh.wav";

  const SherpaOnnxWave *wave = SherpaOnnxReadWave(wav_filename);
  if (wave == NULL) {
    fprintf(stderr, "Failed to read %s\n", wav_filename);
    return -1;
  }

  SherpaOnnxOfflineSpeakerDiarizationConfig config;
  memset(&config, 0, sizeof(config));

  config.segmentation.pyannote.model = segmentation_model;
  // A value of 0 also uses the default of 0.1.
  config.segmentation.pyannote.window_shift_ratio = 0.1f;
  config.embedding.model = embedding_extractor_model;

  // the test wave ./0-four-speakers-zh.wav has 4 speakers, so
  // we set num_clusters to 4
  //
  config.clustering.num_clusters = 4;
  // If you don't know the number of speakers in the test wave file, please
  // use
  // config.clustering.threshold = 0.5; // You need to tune this threshold

  const SherpaOnnxOfflineSpeakerDiarization *sd =
      SherpaOnnxCreateOfflineSpeakerDiarization(&config);

  if (!sd) {
    fprintf(stderr, "Failed to initialize offline speaker diarization\n");
    SherpaOnnxFreeWave(wave);
    return -1;
  }

  int ok = 0;
  const SherpaOnnxOfflineSpeakerDiarizationResult *result = NULL;
  const SherpaOnnxOfflineSpeakerDiarizationSegment *segments = NULL;
  if (SherpaOnnxOfflineSpeakerDiarizationGetSampleRate(sd) !=
      wave->sample_rate) {
    fprintf(
        stderr,
        "Expected sample rate: %d. Actual sample rate from the wave file: %d\n",
        SherpaOnnxOfflineSpeakerDiarizationGetSampleRate(sd),
        wave->sample_rate);
    goto failed;
  }

  result = SherpaOnnxOfflineSpeakerDiarizationProcessWithCallback(
      sd, wave->samples, wave->num_samples, ProgressCallback, NULL);
  if (!result) {
    fprintf(stderr, "Failed to do speaker diarization");
    goto failed;
  }

  int32_t num_segments =
      SherpaOnnxOfflineSpeakerDiarizationResultGetNumSegments(result);

  segments = SherpaOnnxOfflineSpeakerDiarizationResultSortByStartTime(result);

  for (int32_t i = 0; i != num_segments; ++i) {
    fprintf(stderr, "%.3f -- %.3f speaker_%02d\n", segments[i].start,
            segments[i].end, segments[i].speaker);
  }

  ok = CheckStreamProcessing(sd, config, wave);

failed:

  SherpaOnnxOfflineSpeakerDiarizationDestroySegment(segments);
  SherpaOnnxOfflineSpeakerDiarizationDestroyResult(result);
  SherpaOnnxDestroyOfflineSpeakerDiarization(sd);
  SherpaOnnxFreeWave(wave);

  return ok ? 0 : 1;
}
