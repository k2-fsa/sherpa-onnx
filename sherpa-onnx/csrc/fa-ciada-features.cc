// sherpa-onnx/csrc/fa-ciada-features.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/fa-ciada-features.h"

#include <algorithm>
#include <cmath>
#include <future>  // NOLINT
#include <limits>
#include <random>
#include <vector>

#include "kaldi-native-fbank/csrc/feature-fbank.h"
#include "kaldi-native-fbank/csrc/feature-window.h"

namespace sherpa_onnx {

// The value below which a share q of the values lies, with linear
// interpolation between the two nearest values.
static float Quantile(std::vector<float> *v, float q) {
  double pos = (v->size() - 1) * static_cast<double>(q);
  auto k = static_cast<size_t>(pos);
  std::nth_element(v->begin(), v->begin() + k, v->end());
  float low = (*v)[k];
  if (k + 1 >= v->size()) {
    return low;
  }
  float high = *std::min_element(v->begin() + k + 1, v->end());
  return static_cast<float>(low + (high - low) * (pos - k));
}

// What to multiply a quiet recording by to bring its louder parts to -18 dBFS.
// It is 1 if the recording is loud enough.
static float ComputeGain(const std::vector<float> &samples) {
  constexpr float kTargetDb = -18;
  constexpr int32_t kFrame = kCiadaSampleRate / 40;  // 25 ms
  // 2.5 ms. Subtracting the mean of every group removes a constant offset and
  // the hum of the mains, which should not count as loudness.
  constexpr int32_t kGroup = 40;

  auto num_frames = static_cast<int32_t>(samples.size() / kFrame);
  if (num_frames == 0) {
    return 1;
  }

  std::vector<float> power(num_frames);
  const float *p = samples.data();
  for (int32_t i = 0; i != num_frames; ++i) {
    double sum = 0;
    for (int32_t k = 0; k != kFrame / kGroup; ++k, p += kGroup) {
      float mean = 0;
      for (int32_t s = 0; s != kGroup; ++s) {
        mean += p[s];
      }
      mean /= kGroup;
      for (int32_t s = 0; s != kGroup; ++s) {
        sum += (p[s] - mean) * (p[s] - mean);
      }
    }
    power[i] = static_cast<float>(sum / kFrame);
  }

  float usual = Quantile(&power, 0.90f);
  float loudest = Quantile(&power, 0.99f);
  // loudest counts if speech is only a small part of the recording
  float level = 10 * std::log10(std::max({usual, loudest / 10, 1e-20f}));
  float gain_db = std::min(std::max(kTargetDb - level, 0.0f), 100.0f);
  return std::pow(10.0f, gain_db / 20);
}

void PrepareCiadaSamples(std::vector<float> *samples) {
  for (float &s : *samples) {
    if (!std::isfinite(s)) {
      s = 0;
    }
  }

  float gain = ComputeGain(*samples);
  if (gain != 1) {
    for (float &s : *samples) {
      s *= gain;
    }
  }

  constexpr float kNoise = 5.6e-4f;         // -65 dBFS
  constexpr float kDigitalSilence = 1e-9f;  // mean square, i.e., -90 dBFS
  constexpr int32_t kBlock = kCiadaSampleRate / 100;

  // The seed is fixed so that a recording always gives the same result
  std::mt19937 rng(0);  // NOLINT
  std::normal_distribution<float> noise(0, kNoise);
  for (size_t begin = 0; begin < samples->size(); begin += kBlock) {
    size_t end = std::min(begin + kBlock, samples->size());
    float power = 0;
    for (size_t i = begin; i != end; ++i) {
      power += (*samples)[i] * (*samples)[i];
    }
    if (power / kBlock < kDigitalSilence) {
      for (size_t i = begin; i != end; ++i) {
        (*samples)[i] += noise(rng);
      }
    }
  }
}

// @param num_zeros Number of zeros to put before the samples.
// @param num_threads With more than one, two threads share the frames.
static std::vector<float> ComputeLogMel(const knf::FbankOptions &opts,
                                        const float *samples, int32_t n,
                                        int32_t num_zeros,
                                        int32_t num_threads) {
  std::vector<float> wave(num_zeros);
  wave.insert(wave.end(), samples, samples + n);
  int32_t num_frames = knf::NumFrames(wave.size(), opts.frame_opts);
  int32_t dim = opts.mel_opts.num_bins;
  std::vector<float> ans(static_cast<size_t>(num_frames) * dim);

  auto compute = [&](int32_t begin, int32_t end) {
    knf::FbankComputer computer(opts);
    knf::FeatureWindowFunction window_function(opts.frame_opts);
    std::vector<float> window;
    for (int32_t i = begin; i != end; ++i) {
      std::fill(window.begin(), window.end(), 0);
      knf::ExtractWindow(0, wave, i, opts.frame_opts, window_function, &window);
      computer.Compute(0, 1, &window,
                       ans.data() + static_cast<size_t>(i) * dim);
    }
  };
  int32_t middle = num_threads > 1 ? num_frames / 2 : 0;
  auto first_half =
      std::async(num_threads > 1 ? std::launch::async : std::launch::deferred,
                 compute, 0, middle);
  compute(middle, num_frames);
  first_half.get();
  return ans;
}

static knf::FbankOptions GetFbankOptions(int32_t num_bins, float low_freq,
                                         float frame_length_ms,
                                         float frame_shift_ms,
                                         const char *window_type) {
  knf::FbankOptions opts;
  opts.frame_opts.samp_freq = kCiadaSampleRate;
  opts.frame_opts.frame_length_ms = frame_length_ms;
  opts.frame_opts.frame_shift_ms = frame_shift_ms;
  opts.frame_opts.window_type = window_type;
  opts.frame_opts.dither = 0;
  opts.frame_opts.snip_edges = false;
  opts.mel_opts.num_bins = num_bins;
  opts.mel_opts.low_freq = low_freq;
  opts.mel_opts.high_freq = 7600;
  return opts;
}

std::vector<float> ComputeCiadaFbank(const float *samples, int32_t n,
                                     int32_t num_threads /*= 1*/) {
  std::vector<float> ans =
      ComputeLogMel(GetFbankOptions(kCiadaFbankDim, 20, 25, 10, "povey"),
                    samples, n, 0, num_threads);

  // The speech model needs a few frames
  constexpr int32_t kMinFrames = 9;
  if (ans.size() < kMinFrames * kCiadaFbankDim) {
    ans.resize(kMinFrames * kCiadaFbankDim,
               std::log(std::numeric_limits<float>::epsilon()));
  }
  return ans;
}

// Returns for every step whether there may be speech: it is false deep inside
// a silence, i.e., more than 0.3 s away from anything loud and from anything
// that the speech model has recognized.
static std::vector<char> FindActiveSteps(const std::vector<float> &mel,
                                         const float *log_probs,
                                         int32_t num_rows, int32_t vocab_size) {
  constexpr int32_t kNear = 60;  // steps, i.e., 0.3 s
  auto n = static_cast<int32_t>(mel.size() / kCiadaMelDim);

  std::vector<float> mean(n);
  for (int32_t t = 0; t != n; ++t) {
    const float *p = mel.data() + static_cast<size_t>(t) * kCiadaMelDim;
    float sum = 0;
    for (int32_t k = 0; k != kCiadaMelDim; ++k) {
      sum += p[k];
    }
    mean[t] = sum / kCiadaMelDim;
  }

  std::vector<float> loudness(n);  // averaged over 5 steps
  for (int32_t t = 0; t != n; ++t) {
    float sum = 0;
    for (int32_t k = -2; k <= 2; ++k) {
      sum += mean[std::min(std::max(t + k, 0), n - 1)];
    }
    loudness[t] = sum / 5;
  }

  std::vector<float> tmp = loudness;
  float low = Quantile(&tmp, 0.05f);
  float high = Quantile(&tmp, 0.99f);
  float threshold = std::min(low + 1.5f, (low + high) / 2);

  std::vector<char> on(n);
  for (int32_t t = 0; t != n; ++t) {
    on[t] = loudness[t] > threshold;
  }
  for (int32_t r = 0; r != num_rows; ++r) {
    float blank = log_probs[static_cast<size_t>(r) * vocab_size];
    if (1 - std::exp(blank) > 0.2f) {
      // The center of row r lies between step 4 * r + 6 and 4 * r + 7
      for (int32_t k = 0; k != kCiadaStepsPerRow; ++k) {
        int32_t t = r * kCiadaStepsPerRow + 5 + k;
        if (t < n) {
          on[t] = 1;
        }
      }
    }
  }

  std::vector<int32_t> count(n + 1);  // number of steps before t that are on
  for (int32_t t = 0; t != n; ++t) {
    count[t + 1] = count[t] + on[t];
  }
  for (int32_t t = 0; t != n; ++t) {
    on[t] = count[std::min(t + kNear + 1, n)] > count[std::max(t - kNear, 0)];
  }
  return on;
}

// Returns the 90th percentile of each band over the given steps.
static std::vector<float> UsualLoudness(const std::vector<float> &mel,
                                        const int32_t *steps, int32_t n) {
  std::vector<float> ans(kCiadaMelDim);
  std::vector<float> band(n);
  for (int32_t k = 0; k != kCiadaMelDim; ++k) {
    for (int32_t i = 0; i != n; ++i) {
      band[i] = mel[static_cast<size_t>(steps[i]) * kCiadaMelDim + k];
    }
    ans[k] = Quantile(&band, 0.90f);
  }
  return ans;
}

// Brings passages that are much louder or quieter than the rest (e.g., a second
// speaker far away from the microphone) closer to it.
static void LevelPassages(const std::vector<int32_t> &active_steps,
                          std::vector<float> *mel) {
  constexpr int32_t kNear = 800;   // steps, i.e., 4 s
  constexpr int32_t kEvery = 400;  // steps
  auto num_active = static_cast<int32_t>(active_steps.size());
  if (num_active <= 2 * kNear) {
    return;
  }

  auto num_steps = static_cast<int32_t>(mel->size() / kCiadaMelDim);
  auto index_of = [&active_steps](int32_t t) {
    return static_cast<int32_t>(
        std::lower_bound(active_steps.begin(), active_steps.end(), t) -
        active_steps.begin());
  };

  std::vector<float> offsets;  // one for every kEvery steps
  for (int32_t t = 0; t < num_steps + kEvery; t += kEvery) {
    int32_t begin = index_of(t - kNear);
    int32_t end = index_of(t + kNear);
    if (end - begin < kNear) {
      // There is little speech nearby. Use the nearest 4 s of it.
      begin =
          std::max(0, std::min(index_of(t) - kNear / 2, num_active - kNear));
      end = begin + kNear;
    }
    std::vector<float> usual =
        UsualLoudness(*mel, active_steps.data() + begin, end - begin);
    float mean = 0;
    for (float u : usual) {
      mean += u;
    }
    mean /= kCiadaMelDim;
    // Ordinary ups and downs stay as they are
    offsets.push_back(std::copysign(std::max(0.0f, std::abs(mean) - 1), mean));
  }

  for (int32_t t = 0; t != num_steps; ++t) {
    int32_t i = t / kEvery;
    float w = static_cast<float>(t % kEvery) / kEvery;
    float offset = offsets[i] + (offsets[i + 1] - offsets[i]) * w;
    float *p = mel->data() + static_cast<size_t>(t) * kCiadaMelDim;
    for (int32_t k = 0; k != kCiadaMelDim; ++k) {
      p[k] -= offset;
    }
  }
}

std::vector<float> ComputeCiadaMel(const float *samples, int32_t n) {
  // With half a shift of zeros in front, step t is centered on t * 5 ms.
  return ComputeLogMel(GetFbankOptions(kCiadaMelDim, 60, 20, 5, "hanning"),
                       samples, n, kCiadaStepSamples / 2, 1);
}

void NormalizeCiadaMel(const float *log_probs, int32_t num_rows,
                       int32_t vocab_size, std::vector<float> *mel_ptr) {
  std::vector<float> &mel = *mel_ptr;
  if (mel.empty()) {
    return;
  }

  std::vector<char> on = FindActiveSteps(mel, log_probs, num_rows, vocab_size);
  std::vector<int32_t> steps;
  for (size_t t = 0; t != on.size(); ++t) {
    if (on[t]) {
      steps.push_back(static_cast<int32_t>(t));
    }
  }
  bool has_silence = !steps.empty() && steps.size() != on.size();
  if (!has_silence) {
    steps.resize(on.size());
    for (size_t t = 0; t != on.size(); ++t) {
      steps[t] = static_cast<int32_t>(t);
    }
  }

  float floor = *std::max_element(mel.begin(), mel.end()) - 18;
  for (float &m : mel) {
    m = std::max(m, floor);
  }

  std::vector<float> usual =
      UsualLoudness(mel, steps.data(), static_cast<int32_t>(steps.size()));
  for (size_t i = 0; i != mel.size(); ++i) {
    mel[i] -= usual[i % kCiadaMelDim];
  }

  LevelPassages(steps, &mel);

  for (float &m : mel) {
    m = m / 3 + 1;
  }
}

}  // namespace sherpa_onnx
