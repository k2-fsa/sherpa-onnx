// sherpa-onnx/csrc/fa-ciada-features.h
//
// Copyright (c)  2026  Xiaomi Corporation

#ifndef SHERPA_ONNX_CSRC_FA_CIADA_FEATURES_H_
#define SHERPA_ONNX_CSRC_FA_CIADA_FEATURES_H_

#include <stdint.h>

#include <vector>

namespace sherpa_onnx {

constexpr int32_t kCiadaSampleRate = 16000;

// The aligner works on steps of 5 ms. Step t is centered on t * 5 ms.
constexpr int32_t kCiadaStepSamples = 80;
constexpr float kCiadaStepSeconds = 0.005f;

// The speech model gives one row per 20 ms, i.e., per 4 steps.
constexpr int32_t kCiadaRowSamples = 320;
constexpr int32_t kCiadaStepsPerRow = 4;

constexpr int32_t kCiadaFbankDim = 80;
constexpr int32_t kCiadaMelDim = 40;

// Makes a quiet recording louder and puts an inaudible noise in place of
// digital silence, which the networks have never seen. NaN and infinity
// become 0.
//
// @param samples 16 kHz samples in the range [-1, 1]. Changed in place.
void PrepareCiadaSamples(std::vector<float> *samples);

// Input of the speech model: kCiadaFbankDim log-mel bands every 10 ms.
//
// @param num_threads With more than one, two threads share the work.
//
// @return A row-major matrix of shape (num_frames, kCiadaFbankDim).
std::vector<float> ComputeCiadaFbank(const float *samples, int32_t n,
                                     int32_t num_threads = 1);

// kCiadaMelDim log-mel bands every 5 ms.
//
// @param samples 16 kHz samples in the range [-1, 1].
// @param n Number of samples.
//
// @return A row-major matrix of shape (num_steps, kCiadaMelDim).
std::vector<float> ComputeCiadaMel(const float *samples, int32_t n);

// Makes the input of the listening network: it normalizes the log-mel bands by
// the loudness of the speech in the recording.
//
// @param log_probs The output of the speech model for the same samples, of
//                  shape (num_rows, vocab_size). It tells where there is
//                  speech.
// @param num_rows Number of rows of log_probs.
// @param vocab_size Number of columns of log_probs. Column 0 is the blank.
// @param mel It is returned by ComputeCiadaMel(). Changed in place.
void NormalizeCiadaMel(const float *log_probs, int32_t num_rows,
                       int32_t vocab_size, std::vector<float> *mel);

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_FA_CIADA_FEATURES_H_
