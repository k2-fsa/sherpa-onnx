// sherpa-onnx/csrc/ten-vad-model.cc
//
// Copyright (c)  2025  Xiaomi Corporation

#include "sherpa-onnx/csrc/ten-vad-model.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#if __ANDROID_API__ >= 9
#include "android/asset_manager.h"
#include "android/asset_manager_jni.h"
#endif

#if __OHOS__
#include "rawfile/raw_file_manager.h"
#endif

#include "Eigen/Dense"
#include "kaldi-native-fbank/csrc/mel-computations.h"
#include "kaldi-native-fbank/csrc/rfft.h"
#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/onnx-utils.h"
#include "sherpa-onnx/csrc/session.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

class TenVadModel::Impl {
 public:
  explicit Impl(const VadModelConfig &config)
      : config_(config),
        rfft_(1024),
        env_(ORT_LOGGING_LEVEL_ERROR),
        sess_opts_(GetSessionOptions(config)),
        allocator_{},
        sample_rate_(16000) {
    sess_ = std::make_unique<Ort::Session>(
        env_, SHERPA_ONNX_TO_ORT_PATH(config.ten_vad.model), sess_opts_);
    Init(nullptr, 0);
  }

  template <typename Manager>
  Impl(Manager *mgr, const VadModelConfig &config)
      : config_(config),
        rfft_(1024),
        env_(ORT_LOGGING_LEVEL_ERROR),
        sess_opts_(GetSessionOptions(config)),
        allocator_{},
        sample_rate_(16000) {
    auto buf = ReadFile(mgr, config.ten_vad.model);
    Init(buf.data(), buf.size());
  }

  float Run(const float *samples, int32_t n, float *last_sample,
            std::vector<float> *last_features,
            std::vector<Ort::Value> *states) {
    ComputeFeatures(samples, n, last_sample, last_features);

    auto memory_info =
        Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);

    std::array<int64_t, 3> x_shape = {1, 3, 41};

    Ort::Value x = Ort::Value::CreateTensor(memory_info, last_features->data(),
                                            last_features->size(),
                                            x_shape.data(), x_shape.size());

    std::vector<Ort::Value> inputs;
    inputs.reserve(input_names_.size());

    inputs.push_back(std::move(x));
    for (auto &s : *states) {
      inputs.push_back(std::move(s));
    }

    auto out =
        sess_->Run({}, input_names_ptr_.data(), inputs.data(), inputs.size(),
                   output_names_ptr_.data(), output_names_ptr_.size());

    for (int32_t i = 1; i != static_cast<int32_t>(output_names_.size()); ++i) {
      (*states)[i - 1] = std::move(out[i]);
    }

    float prob = out[0].GetTensorData<float>()[0];

    return prob;
  }
  float Compute(const float *samples, int32_t n, VadModelState *state) {
    if (state->last_features.empty()) {
      // (3, 41), row major
      state->last_features.resize(3 * 41);
      std::fill(state->last_features.begin(), state->last_features.end(), 0.0f);
    }

    std::vector<Ort::Value> states;
    if (state->states.empty()) {
      InitStates(&states);
    } else {
      CopyFromModelState(*state, &states, allocator_);
    }

    float prob =
        Run(samples, n, &state->last_sample, &state->last_features, &states);
    CopyToModelState(states, state);
    return prob;
  }

  bool IsSpeech(const float *samples, int32_t n, VadModelState *state) {
    if (n != WindowSize()) {
      SHERPA_ONNX_LOGE("n: %d != window_size: %d", n, WindowSize());
      SHERPA_ONNX_EXIT(-1);
    }

    float prob = Compute(samples, n, state);

    float threshold = config_.ten_vad.threshold;

    state->current_sample += config_.ten_vad.window_size;

    if (prob > threshold && state->temp_end != 0) {
      state->temp_end = 0;
    }

    if (prob > threshold && state->temp_start == 0) {
      // start speaking, but we require that it must satisfy
      // min_speech_duration
      state->temp_start = state->current_sample;
      return false;
    }

    if (prob > threshold && state->temp_start != 0 && !state->triggered) {
      if (state->current_sample - state->temp_start < min_speech_samples_) {
        return false;
      }

      state->triggered = true;

      return true;
    }

    if ((prob < threshold) && !state->triggered) {
      // silence
      state->temp_start = 0;
      state->temp_end = 0;
      return false;
    }

    if ((prob > threshold - 0.15) && state->triggered) {
      // speaking
      state->temp_end = 0;
      return true;
    }

    if ((prob > threshold) && !state->triggered) {
      // start speaking
      state->triggered = true;

      return true;
    }

    if ((prob < threshold) && state->triggered) {
      // stop to speak
      if (state->temp_end == 0) {
        state->temp_end = state->current_sample;
      }

      if (state->current_sample - state->temp_end < min_silence_samples_) {
        // continue speaking
        return true;
      }
      // stopped speaking
      state->temp_start = 0;
      state->temp_end = 0;
      state->triggered = false;
      return false;
    }

    return false;
  }

  int32_t WindowShift() const { return config_.ten_vad.window_size; }

  int32_t WindowSize() const { return config_.ten_vad.window_size; }

  int32_t SampleRate() const { return sample_rate_; }

  int32_t MinSilenceDurationSamples() const { return min_silence_samples_; }

  int32_t MinSpeechDurationSamples() const { return min_speech_samples_; }

  void SetMinSilenceDuration(float s) {
    min_silence_samples_ = sample_rate_ * s;
  }

  void SetThreshold(float threshold) { config_.ten_vad.threshold = threshold; }

 private:
  void Init(void *model_data, size_t model_data_length) {
    if (config_.ten_vad.window_size > 768) {
      SHERPA_ONNX_LOGE("Windows size %d for ten-vad is too large",
                       config_.ten_vad.window_size);
      SHERPA_ONNX_EXIT(-1);
    }

    if (model_data) {
      sess_ = std::make_unique<Ort::Session>(env_, model_data,
                                             model_data_length, sess_opts_);
    } else if (!sess_) {
      SHERPA_ONNX_LOGE(
          "Please pass model data or initialize the session outside of "
          "this function");
      SHERPA_ONNX_EXIT(-1);
    }

    Ort::ModelMetadata meta_data = sess_->GetModelMetadata();
    Ort::AllocatorWithDefaultOptions allocator;
    SHERPA_ONNX_READ_META_DATA_WITH_DEFAULT(sample_rate_, "sample_rate", 16000);
    if (sample_rate_ <= 0) {
      SHERPA_ONNX_LOGE("Invalid VAD model sample rate: %d",
                       static_cast<int32_t>(sample_rate_));
      SHERPA_ONNX_EXIT(-1);
    }
    min_silence_samples_ = sample_rate_ * config_.ten_vad.min_silence_duration;
    min_speech_samples_ = sample_rate_ * config_.ten_vad.min_speech_duration;

    GetInputNames(sess_.get(), &input_names_, &input_names_ptr_);
    GetOutputNames(sess_.get(), &output_names_, &output_names_ptr_);

    InitMelBanks();

    Check();

    tmp_samples_.resize(1024);
  }

  // The state tensors a fresh stream starts from: four zeroed
  // (1, 64) tensors.
  void InitStates(std::vector<Ort::Value> *states) {
    std::array<int64_t, 2> shape{1, 64};

    states->clear();
    states->reserve(4);
    for (int32_t i = 0; i != 4; ++i) {
      Ort::Value s = Ort::Value::CreateTensor<float>(allocator_, shape.data(),
                                                     shape.size());

      Fill<float>(&s, 0);
      states->push_back(std::move(s));
    }
  }

  void InitMelBanks() {
    knf::FrameExtractionOptions frame_opts;

    // Keep the FFT size at 1024 samples at the model sample rate.
    frame_opts.samp_freq = sample_rate_;
    frame_opts.frame_length_ms = 1024.0f * 1000 / sample_rate_;

    knf::MelBanksOptions mel_opts;
    mel_opts.is_librosa = true;
    mel_opts.norm = "";
    mel_opts.use_slaney_mel_scale = true;
    mel_opts.floor_to_int_bin = true;
    mel_opts.low_freq = 0;
    mel_opts.high_freq = sample_rate_ / 2.0f;
    mel_opts.num_bins = 40;

    mel_banks_ = std::make_unique<knf::MelBanks>(mel_opts, frame_opts, 1.0f);

    features_.resize(41);
  }

  void Check() {
    // get meta data
    Ort::ModelMetadata meta_data = sess_->GetModelMetadata();
    if (config_.debug) {
      std::ostringstream os;
      os << "---ten-vad---\n";
      PrintModelMetadata(os, meta_data);
#if __OHOS__
      SHERPA_ONNX_LOGE("%{public}s\n", os.str().c_str());
#else
      SHERPA_ONNX_LOGE("%s\n", os.str().c_str());
#endif
    }
    Ort::AllocatorWithDefaultOptions allocator;  // used in the macro below

    std::string model_type;
    SHERPA_ONNX_READ_META_DATA_STR_ALLOW_EMPTY(model_type, "model_type");

    if (model_type.empty()) {
      SHERPA_ONNX_LOGE(
          "Please download ten-vad.onnx or ten-vad.int8.onnx from\n"
          "https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models"
          "\nWe have added meta data to the original ten-vad.onnx from\n"
          "https://github.com/TEN-framework/ten-vad");
      SHERPA_ONNX_EXIT(-1);
    }

    if (model_type != "ten-vad") {
      SHERPA_ONNX_LOGE("Expect model type 'ten-vad', given '%s'",
                       model_type.c_str());
      SHERPA_ONNX_EXIT(-1);
    }

    SHERPA_ONNX_READ_META_DATA_VEC_FLOAT(mean_, "mean");
    SHERPA_ONNX_READ_META_DATA_VEC_FLOAT(inv_stddev_, "inv_stddev");
    SHERPA_ONNX_READ_META_DATA_VEC_FLOAT(window_, "window");

    if (mean_.size() != 41) {
      SHERPA_ONNX_LOGE(
          "Incorrect size of the mean vector. Given %d, expected 41",
          static_cast<int32_t>(mean_.size()));
      SHERPA_ONNX_EXIT(-1);
    }

    if (inv_stddev_.size() != 41) {
      SHERPA_ONNX_LOGE(
          "Incorrect size of the inv_stddev vector. Given %d, expected 41",
          static_cast<int32_t>(inv_stddev_.size()));
      SHERPA_ONNX_EXIT(-1);
    }

    if (window_.size() != 768) {
      SHERPA_ONNX_LOGE(
          "Incorrect size of the window vector. Given %d, expected 768",
          static_cast<int32_t>(window_.size()));
      SHERPA_ONNX_EXIT(-1);
    }
  }

  static void Scale(const float *samples, int32_t n, float *out) {
    Eigen::Map<const Eigen::ArrayXf> input(samples, n);
    Eigen::Map<Eigen::ArrayXf> output(out, n);
    constexpr float kScale = 32768.0f;
    output = input * kScale;
  }

  static void Preemphasis(const float *samples, int32_t n, float *out,
                          float *last_sample) {
    float t = samples[n - 1];

    for (int32_t i = n - 1; i > 0; --i) {
      out[i] = samples[i] - 0.97 * samples[i - 1];
    }

    out[0] = samples[0] - 0.97 * (*last_sample);

    *last_sample = t;
  }

  static void ApplyWindow(const float *samples, const float *window, int32_t n,
                          float *out) {
    Eigen::Map<const Eigen::ArrayXf> samp_vec(samples, n);
    Eigen::Map<const Eigen::ArrayXf> win_vec(window, n);
    Eigen::Map<Eigen::ArrayXf> out_vec(out, n);
    out_vec = samp_vec * win_vec;
  }

  static void ComputePowerSpectrum(const float *fft_bins, int32_t n,
                                   float *out) {
    out[0] = fft_bins[0] * fft_bins[0];
    out[n - 1] = fft_bins[1] * fft_bins[1];

    for (int32_t i = 1; i < n / 2; ++i) {
      float real = fft_bins[2 * i];
      float imag = fft_bins[2 * i + 1];
      out[i] = real * real + imag * imag;
    }
  }

  static void LogMel(const float *in, int32_t n, float *out) {
    Eigen::Map<const Eigen::ArrayXf> input(in, n);
    Eigen::Map<Eigen::ArrayXf> output(out, n);
    // 20.79441541679836 is log(32768*32768)
    constexpr float kLogScale = 20.79441541679836f;
    output = (input + 1e-10f).log() - kLogScale;
  }

  void ApplyNormalization(const float *in, float *out) const {
    int32_t dim = static_cast<int32_t>(mean_.size());

    Eigen::Map<const Eigen::ArrayXf> input(in, dim);
    Eigen::Map<Eigen::ArrayXf> output(out, dim);
    Eigen::Map<const Eigen::ArrayXf> mean_vec(mean_.data(), dim);
    Eigen::Map<const Eigen::ArrayXf> inv_stddev_vec(inv_stddev_.data(), dim);
    output = (input - mean_vec) * inv_stddev_vec;
  }

  void ComputeFeatures(const float *samples, int32_t n, float *last_sample,
                       std::vector<float> *last_features) {
    std::fill(tmp_samples_.begin() + n, tmp_samples_.end(), 0.0f);

    Scale(samples, n, tmp_samples_.data());

    Preemphasis(tmp_samples_.data(), n, tmp_samples_.data(), last_sample);
    ApplyWindow(tmp_samples_.data(), window_.data(), n, tmp_samples_.data());

    rfft_.Compute(tmp_samples_.data());
    auto &power_spectrum = tmp_samples_;
    ComputePowerSpectrum(tmp_samples_.data(), tmp_samples_.size(),
                         power_spectrum.data());

    // note only the first half of power_spectrum is used inside Compute()
    mel_banks_->Compute(power_spectrum.data(), features_.data());
    LogMel(features_.data(), static_cast<int32_t>(features_.size()) - 1,
           features_.data());

    // Note(fangjun): The ten-vad model expects a pitch feature, but we set it
    // to 0 as a simplification. This may reduce performance as noted
    // in the PR #2377
    features_.back() = 0;

    ApplyNormalization(features_.data(), features_.data());

    std::memmove(last_features->data(),
                 last_features->data() + features_.size(),
                 2 * features_.size() * sizeof(float));
    std::copy(features_.begin(), features_.end(),
              last_features->begin() + 2 * features_.size());
  }

 private:
  VadModelConfig config_;
  knf::Rfft rfft_;
  std::unique_ptr<knf::MelBanks> mel_banks_;

  Ort::Env env_;
  Ort::SessionOptions sess_opts_;
  Ort::AllocatorWithDefaultOptions allocator_;

  std::unique_ptr<Ort::Session> sess_;

  std::vector<std::string> input_names_;
  std::vector<const char *> input_names_ptr_;

  std::vector<std::string> output_names_;
  std::vector<const char *> output_names_ptr_;

  int64_t sample_rate_;
  int32_t min_silence_samples_ = 0;
  int32_t min_speech_samples_ = 0;

  std::vector<float> mean_;
  std::vector<float> inv_stddev_;
  std::vector<float> window_;

  std::vector<float> features_;
  std::vector<float> tmp_samples_;  // (1024,)
};

TenVadModel::TenVadModel(const VadModelConfig &config)
    : impl_(std::make_unique<Impl>(config)) {}

template <typename Manager>
TenVadModel::TenVadModel(Manager *mgr, const VadModelConfig &config)
    : impl_(std::make_unique<Impl>(mgr, config)) {}

TenVadModel::~TenVadModel() = default;

bool TenVadModel::IsSpeech(const float *samples, int32_t n,
                           VadModelState *state) {
  return impl_->IsSpeech(samples, n, state);
}

int32_t TenVadModel::WindowSize() const { return impl_->WindowSize(); }

int32_t TenVadModel::SampleRate() const { return impl_->SampleRate(); }

int32_t TenVadModel::WindowShift() const { return impl_->WindowShift(); }

int32_t TenVadModel::MinSilenceDurationSamples() const {
  return impl_->MinSilenceDurationSamples();
}

int32_t TenVadModel::MinSpeechDurationSamples() const {
  return impl_->MinSpeechDurationSamples();
}

void TenVadModel::SetMinSilenceDuration(float s) {
  impl_->SetMinSilenceDuration(s);
}

void TenVadModel::SetThreshold(float threshold) {
  impl_->SetThreshold(threshold);
}

float TenVadModel::Compute(const float *samples, int32_t n,
                           VadModelState *state) {
  return impl_->Compute(samples, n, state);
}

#if __ANDROID_API__ >= 9
template TenVadModel::TenVadModel(AAssetManager *mgr,
                                  const VadModelConfig &config);
#endif

#if __OHOS__
template TenVadModel::TenVadModel(NativeResourceManager *mgr,
                                  const VadModelConfig &config);
#endif

}  // namespace sherpa_onnx
