/**
 * Copyright (c)  2022  Xiaomi Corporation (authors: Daniel Povey)
 * Copyright (c)  2023                     (Pingfeng Luo)
 *
 */
// This file is copied from k2/csrc/utils.h
#ifndef SHERPA_ONNX_CSRC_MATH_H_
#define SHERPA_ONNX_CSRC_MATH_H_

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

#include "Eigen/Dense"

namespace sherpa_onnx {

// logf(FLT_EPSILON)
#define SHERPA_ONNX_MIN_LOG_DIFF_FLOAT -15.9423847198486328125f

// log(DBL_EPSILON)
#define SHERPA_ONNX_MIN_LOG_DIFF_DOUBLE \
  -36.0436533891171535515240975655615329742431640625

template <typename T>
struct LogAdd;

template <>
struct LogAdd<double> {
  double operator()(double x, double y) const {
    double diff = 0.0;

    if (x < y) {
      diff = x - y;
      x = y;
    } else {
      diff = y - x;
    }
    // diff is negative.  x is now the larger one.

    if (diff >= SHERPA_ONNX_MIN_LOG_DIFF_DOUBLE) {
      double res = 0.0;
      res = x + log1p(exp(diff));
      return res;
    }

    return x;  // return the larger one.
  }
};

template <>
struct LogAdd<float> {
  float operator()(float x, float y) const {
    float diff = 0.0f;

    if (x < y) {
      diff = x - y;
      x = y;
    } else {
      diff = y - x;
    }
    // diff is negative.  x is now the larger one.

    if (diff >= SHERPA_ONNX_MIN_LOG_DIFF_DOUBLE) {
      float res = 0.0f;
      res = x + log1pf(expf(diff));
      return res;
    }

    return x;  // return the larger one.
  }
};

template <class T>
T LogSumExp(const T *input, int32_t input_len) {
  assert(input);
  assert(input_len > 0);

  Eigen::Map<const Eigen::Array<T, Eigen::Dynamic, 1>> vec(input, input_len);
  T m = vec.maxCoeff();
  T sum = (vec - m).exp().sum();
  return m + std::log(sum);
}

template <class T>
void LogSoftmax(T *input, int32_t input_len) {
  assert(input);
  if (input_len <= 0) {
    return;
  }

  Eigen::Map<Eigen::Array<T, Eigen::Dynamic, 1>> vec(input, input_len);
  T m = vec.maxCoeff();
  T sum = (vec - m).exp().sum();
  T offset = m + std::log(sum);
  vec -= offset;
}

template <typename T>
void LogSoftmax(T *in, int32_t w, int32_t h) {
  for (int32_t i = 0; i != h; ++i) {
    LogSoftmax(in, w);
    in += w;
  }
}

template <class T>
bool Softmax(T *input, int32_t input_len) {
  if (input == nullptr || input_len <= 0) return false;

  // Map the raw buffer as an Eigen vector for in-place softmax.
  Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, 1>> vec(input, input_len);

  T m = vec.maxCoeff();
  auto exp_vec = (vec.array() - m).exp();
  vec = exp_vec / exp_vec.sum();
  return true;
}

template <typename T>
bool Softmax(T *in, int32_t w, int32_t h) {
  if (in == nullptr || w <= 0 || h <= 0) return false;

  // Map the row-major buffer as an h x w matrix and softmax each row.
  Eigen::Map<
      Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
      mat(in, h, w);

  // Subtract per-row max for numerical stability, then exp.
  Eigen::Matrix<T, Eigen::Dynamic, 1> row_max = mat.rowwise().maxCoeff();
  mat = (mat.colwise() - row_max).array().exp().matrix();

  // Normalize each row by its sum.
  Eigen::Matrix<T, Eigen::Dynamic, 1> row_sum = mat.rowwise().sum();
  mat = (mat.array().colwise() / row_sum.array()).matrix();
  return true;
}

template <typename T>
void SubtractBlank(T *in, int32_t w, int32_t h, int32_t blank_idx,
                   float blank_penalty) {
  for (int32_t i = 0; i != h; ++i) {
    in[blank_idx] -= blank_penalty;
    in += w;
  }
}

template <class T>
std::vector<int32_t> TopkIndex(const T *vec, int32_t size, int32_t topk) {
  // Clamp topk to [0, size]: std::partial_sort(begin, begin + k, end, cmp)
  // requires k in [0, end-begin]. Callers (e.g. FinalizeLabels in
  // offline-speaker-diarization-pyannote-impl.h) can pass topk > size
  // on short/degenerate inputs; the unclamped call invokes undefined
  // behavior by reading past the end of vec_index. A negative topk would
  // be UB for the same reason.
  int32_t k_num = std::max<int32_t>(0, std::min<int32_t>(size, topk));
  if (k_num == 0) {
    return {};
  }

  constexpr int32_t kSmallTopkThreshold = 32;
  if (k_num <= kSmallTopkThreshold) {
    struct Entry {
      T value;
      int32_t index;
    };

    std::array<Entry, kSmallTopkThreshold> top;
    int32_t count = 0;
    for (int32_t i = 0; i < k_num; ++i) {
      T val = vec[i];
      int32_t pos = count;
      while (pos > 0 && val > top[pos - 1].value) {
        top[pos] = top[pos - 1];
        --pos;
      }
      top[pos] = {val, i};
      ++count;
    }

    T min_val = top[k_num - 1].value;
    for (int32_t i = k_num; i < size; ++i) {
      T val = vec[i];
      if (val > min_val) {
        int32_t pos = k_num - 1;
        while (pos > 0 && val > top[pos - 1].value) {
          top[pos] = top[pos - 1];
          --pos;
        }
        top[pos] = {val, i};
        min_val = top[k_num - 1].value;
      }
    }

    std::vector<int32_t> ans(k_num);
    for (int32_t i = 0; i < k_num; ++i) {
      ans[i] = top[i].index;
    }
    return ans;
  }

  std::vector<int32_t> vec_index(size);
  std::iota(vec_index.begin(), vec_index.end(), 0);

  std::partial_sort(vec_index.begin(), vec_index.begin() + k_num,
                    vec_index.end(), [vec](int32_t index_1, int32_t index_2) {
                      if (vec[index_1] != vec[index_2]) {
                        return vec[index_1] > vec[index_2];
                      }
                      return index_1 < index_2;
                    });

  if (k_num == size) {
    // partial_sort with middle == end fully sorts vec_index; skip the copy.
    return vec_index;
  }
  return {vec_index.begin(), vec_index.begin() + k_num};
}

template <class T>
std::vector<int32_t> TopkIndex(const std::vector<std::vector<T>> &vec,
                               int32_t topk) {
  std::vector<T> flatten;
  flatten.reserve(vec.size() * vec[0].size());
  for (const auto &v : vec) {
    flatten.insert(flatten.end(), v.begin(), v.end());
  }

  return TopkIndex(flatten.data(), flatten.size(), topk);
}

// in_out[i] += src[i] * scale
void ScaleAdd(const float *src, float scale, int32_t n, float *in_out);

// out[i] = src[i] * scale
void Scale(const float *src, float scale, int32_t n, float *out);

std::vector<float> MakeVorbisWindow(int32_t window_length);

// For Paraformer
std::vector<float> ComputeAcousticEmbedding(
    const std::vector<float> &encoder_out, const std::vector<float> &alphas,
    int32_t encoder_dim);

// Transpose a 2-D matrix in row-major
std::vector<float> Transpose(const float *input, int32_t rows, int32_t cols);

/* Compute mean and inverse stddev over rows.
 *
 * @param p  A pointer to a 2-d array of shape (num_rows, num_cols)
 * @param num_rows Number of rows
 * @param num_cols Number of columns
 * @param mean On return, it contains p.mean(axis=0). You don't need to
 *             pre-allocate space for it.
 * @param inv_stddev On return, it contains 1/p.std(axis=0) You don't need to
 *                   pre-allocate space for it.
 */
void ComputeMeanAndInvStd(const float *p, int32_t num_rows, int32_t num_cols,
                          std::vector<float> *mean,
                          std::vector<float> *inv_stddev);

void NormalizeWhisperFeatures(float *features, int32_t num_frames,
                              int32_t feat_dim);

// sample_variance also uses NeMo's reference-centered mean reduction.
void NemoNormalizePerFeature(float *p, int32_t num_frames, int32_t feature_dim,
                             bool sample_variance = false);

int32_t MaxElementIndex(const float *v, int32_t n);

}  // namespace sherpa_onnx
#endif  // SHERPA_ONNX_CSRC_MATH_H_
