// sherpa-onnx/csrc/fire-red-vad-model.cc
// Copyright (c) 2026 Xiaomi Corporation

#include "sherpa-onnx/csrc/fire-red-vad-model.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "Eigen/Dense"

#if __ANDROID_API__ >= 9
#include "android/asset_manager.h"
#include "android/asset_manager_jni.h"
#endif
#if __OHOS__
#include "rawfile/raw_file_manager.h"
#endif

#include "kaldi-native-fbank/csrc/feature-fbank.h"
#include "kaldi-native-fbank/csrc/feature-window.h"
#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/onnx-utils.h"
#include "sherpa-onnx/csrc/session.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

class FireRedVadModel::Impl {
 public:
  explicit Impl(const VadModelConfig &config)
      : config_(config),
        env_(ORT_LOGGING_LEVEL_ERROR),
        sess_opts_(GetSessionOptions(config)),
        allocator_{} {
    sess_ = std::make_unique<Ort::Session>(
        env_, SHERPA_ONNX_TO_ORT_PATH(config.fire_red_vad.model), sess_opts_);
    Init(nullptr, 0);
  }

  template <typename Manager>
  Impl(Manager *mgr, const VadModelConfig &config)
      : config_(config),
        env_(ORT_LOGGING_LEVEL_ERROR),
        sess_opts_(GetSessionOptions(config)),
        allocator_{} {
    auto model = ReadFile(mgr, config.fire_red_vad.model);
    Init(model.data(), model.size());
  }

  float Compute(const float *samples, int32_t n, VadModelState *state) {
    if (n != WindowSize()) {
      SHERPA_ONNX_LOGE("n: %d != window_size: %d", n, WindowSize());
      SHERPA_ONNX_EXIT(-1);
    }

    std::scoped_lock lock(mutex_);

    std::vector<float> waveform(samples, samples + n);
    Eigen::Map<Eigen::ArrayXf> waveform_map(waveform.data(), n);
    waveform_map *= 32768.0f;

    std::vector<float> frame;
    float raw_energy = 0;
    knf::ExtractWindow(0, waveform, 0, fbank_opts_.frame_opts, window_function_,
                       &frame, &raw_energy);

    float *feature = inputs_[0].GetTensorMutableData<float>();
    fbank_->Compute(raw_energy, 1.0f, &frame, feature);

    Eigen::Map<Eigen::ArrayXf> feature_map(feature, feat_dim_);
    feature_map = (feature_map + neg_mean_) * inv_stddev_;

    if (state->states.empty()) {
      state->state_shapes = {{num_caches_, 1, cache_channels_, cache_length_}};
      state->states.emplace_back(
          static_cast<size_t>(num_caches_ * cache_channels_ * cache_length_),
          0.0f);
    }

    // These shared tensors are scratch space. The recurrent state belongs
    // to the stream and must be restored before each inference.
    std::copy(state->states[0].begin(), state->states[0].end(),
              inputs_[1].GetTensorMutableData<float>());

    auto outputs =
        sess_->Run({}, input_names_ptr_.data(), inputs_.data(), inputs_.size(),
                   output_names_ptr_.data(), output_names_ptr_.size());

    float prob = outputs[0].GetTensorData<float>()[0];

    const float *cache_out = outputs[1].GetTensorData<float>();
    std::copy(cache_out, cache_out + state->states[0].size(),
              state->states[0].begin());

    return prob;
  }

  bool IsSpeech(const float *samples, int32_t n, VadModelState *state) {
    float prob = Compute(samples, n, state);

    state->current_sample += WindowShift();
    float threshold = config_.fire_red_vad.threshold;

    if (prob > threshold && state->temp_end != 0) {
      state->temp_end = 0;
    }

    if (prob > threshold && state->temp_start == 0) {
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

    if (prob < threshold && !state->triggered) {
      state->temp_start = 0;
      state->temp_end = 0;
      return false;
    }

    if (prob > std::max(threshold - 0.15f, 0.01f) && state->triggered) {
      state->temp_end = 0;
      return true;
    }

    if (prob < threshold && state->triggered) {
      if (state->temp_end == 0) {
        state->temp_end = state->current_sample;
      }

      if (state->current_sample - state->temp_end < min_silence_samples_) {
        return true;
      }

      state->temp_start = 0;
      state->temp_end = 0;
      state->triggered = false;
    }

    return false;
  }

  int32_t WindowSize() const { return frame_length_; }

  int32_t SampleRate() const { return sample_rate_; }

  int32_t WindowShift() const { return frame_shift_; }

  int32_t MinSilenceDurationSamples() const { return min_silence_samples_; }

  int32_t MinSpeechDurationSamples() const { return min_speech_samples_; }

  void SetMinSilenceDuration(float s) {
    min_silence_samples_ = sample_rate_ * s;
  }

  void SetThreshold(float threshold) {
    config_.fire_red_vad.threshold = threshold;
  }

 private:
  void Init(void *model_data, size_t model_data_length) {
    if (model_data) {
      sess_ = std::make_unique<Ort::Session>(env_, model_data,
                                             model_data_length, sess_opts_);
    }
    if (!sess_) {
      SHERPA_ONNX_LOGE("Failed to initialize FireRedVAD ONNX session");
      SHERPA_ONNX_EXIT(-1);
    }

    Ort::ModelMetadata meta_data = sess_->GetModelMetadata();
    Ort::AllocatorWithDefaultOptions allocator;

    std::string model_type;
    SHERPA_ONNX_READ_META_DATA_STR(model_type, "model_type");
    if (model_type != "fire-red-vad") {
      SHERPA_ONNX_LOGE("Expected model_type=fire-red-vad, got: %s",
                       model_type.c_str());
      SHERPA_ONNX_EXIT(-1);
    }

    int32_t normalize_samples = -1;
    SHERPA_ONNX_READ_META_DATA(normalize_samples, "normalize_samples");
    if (normalize_samples != 0) {
      SHERPA_ONNX_LOGE("Expected normalize_samples=0, got: %d",
                       normalize_samples);
      SHERPA_ONNX_EXIT(-1);
    }

    SHERPA_ONNX_READ_META_DATA_WITH_DEFAULT(sample_rate_, "sample_rate", 16000);
    SHERPA_ONNX_READ_META_DATA_WITH_DEFAULT(frame_length_, "frame_length", 400);
    SHERPA_ONNX_READ_META_DATA_WITH_DEFAULT(frame_shift_, "frame_shift", 160);
    SHERPA_ONNX_READ_META_DATA_WITH_DEFAULT(feat_dim_, "feat_dim", 80);
    SHERPA_ONNX_READ_META_DATA_WITH_DEFAULT(num_caches_, "num_caches", 8);
    SHERPA_ONNX_READ_META_DATA_WITH_DEFAULT(cache_channels_, "cache_channels",
                                            128);
    SHERPA_ONNX_READ_META_DATA_WITH_DEFAULT(cache_length_, "cache_length", 19);

    std::vector<float> neg_mean;
    std::vector<float> inv_stddev;
    SHERPA_ONNX_READ_META_DATA_VEC_FLOAT(neg_mean, "neg_mean");
    SHERPA_ONNX_READ_META_DATA_VEC_FLOAT(inv_stddev, "inv_stddev");

    if (sample_rate_ <= 0 || frame_length_ <= 0 || frame_shift_ <= 0 ||
        feat_dim_ != 80 || neg_mean.size() != static_cast<size_t>(feat_dim_) ||
        inv_stddev.size() != static_cast<size_t>(feat_dim_)) {
      SHERPA_ONNX_LOGE("Invalid FireRedVAD model metadata");
      SHERPA_ONNX_EXIT(-1);
    }

    neg_mean_ = Eigen::Map<const Eigen::ArrayXf>(neg_mean.data(), feat_dim_);
    inv_stddev_ =
        Eigen::Map<const Eigen::ArrayXf>(inv_stddev.data(), feat_dim_);

    min_silence_samples_ =
        sample_rate_ * config_.fire_red_vad.min_silence_duration;
    min_speech_samples_ =
        sample_rate_ * config_.fire_red_vad.min_speech_duration;

    fbank_opts_.frame_opts.samp_freq = sample_rate_;
    fbank_opts_.frame_opts.frame_length_ms =
        1000.0f * frame_length_ / sample_rate_;
    fbank_opts_.frame_opts.frame_shift_ms =
        1000.0f * frame_shift_ / sample_rate_;
    fbank_opts_.frame_opts.dither = 0;
    fbank_opts_.frame_opts.snip_edges = true;
    fbank_opts_.mel_opts.num_bins = feat_dim_;

    window_function_ = knf::FeatureWindowFunction(fbank_opts_.frame_opts);
    fbank_ = std::make_unique<knf::FbankComputer>(fbank_opts_);

    GetInputNames(sess_.get(), &input_names_, &input_names_ptr_);
    GetOutputNames(sess_.get(), &output_names_, &output_names_ptr_);

    if (input_names_ != std::vector<std::string>{"feat", "caches_in"} ||
        output_names_ != std::vector<std::string>{"probs", "caches_out"}) {
      SHERPA_ONNX_LOGE("Unexpected FireRedVAD model inputs or outputs");
      SHERPA_ONNX_EXIT(-1);
    }

    std::array<int64_t, 3> feat_shape{1, 1, feat_dim_};
    std::array<int64_t, 4> cache_shape{num_caches_, 1, cache_channels_,
                                       cache_length_};

    inputs_[0] = Ort::Value::CreateTensor<float>(allocator_, feat_shape.data(),
                                                 feat_shape.size());
    inputs_[1] = Ort::Value::CreateTensor<float>(allocator_, cache_shape.data(),
                                                 cache_shape.size());
  }

  VadModelConfig config_;
  Ort::Env env_;
  Ort::SessionOptions sess_opts_;
  Ort::AllocatorWithDefaultOptions allocator_;
  std::unique_ptr<Ort::Session> sess_;
  std::array<Ort::Value, 2> inputs_{Ort::Value{nullptr}, Ort::Value{nullptr}};
  std::vector<std::string> input_names_;
  std::vector<const char *> input_names_ptr_;
  std::vector<std::string> output_names_;
  std::vector<const char *> output_names_ptr_;
  int32_t sample_rate_ = 16000;
  int32_t frame_length_ = 400;
  int32_t frame_shift_ = 160;
  int32_t feat_dim_ = 80;
  int32_t num_caches_ = 8;
  int32_t cache_channels_ = 128;
  int32_t cache_length_ = 19;
  int32_t min_silence_samples_ = 4000;
  int32_t min_speech_samples_ = 4000;

  Eigen::ArrayXf neg_mean_;
  Eigen::ArrayXf inv_stddev_;

  knf::FbankOptions fbank_opts_;
  knf::FeatureWindowFunction window_function_;
  std::unique_ptr<knf::FbankComputer> fbank_;

  std::mutex mutex_;
};

FireRedVadModel::FireRedVadModel(const VadModelConfig &config)
    : impl_(std::make_unique<Impl>(config)) {}

template <typename Manager>
FireRedVadModel::FireRedVadModel(Manager *mgr, const VadModelConfig &config)
    : impl_(std::make_unique<Impl>(mgr, config)) {}

FireRedVadModel::~FireRedVadModel() = default;

bool FireRedVadModel::IsSpeech(const float *p, int32_t n, VadModelState *s) {
  return impl_->IsSpeech(p, n, s);
}

float FireRedVadModel::Compute(const float *p, int32_t n, VadModelState *s) {
  return impl_->Compute(p, n, s);
}

int32_t FireRedVadModel::WindowSize() const { return impl_->WindowSize(); }

int32_t FireRedVadModel::SampleRate() const { return impl_->SampleRate(); }

int32_t FireRedVadModel::WindowShift() const { return impl_->WindowShift(); }

int32_t FireRedVadModel::MinSilenceDurationSamples() const {
  return impl_->MinSilenceDurationSamples();
}

int32_t FireRedVadModel::MinSpeechDurationSamples() const {
  return impl_->MinSpeechDurationSamples();
}

void FireRedVadModel::SetMinSilenceDuration(float s) {
  impl_->SetMinSilenceDuration(s);
}

void FireRedVadModel::SetThreshold(float t) { impl_->SetThreshold(t); }

#if __ANDROID_API__ >= 9
template FireRedVadModel::FireRedVadModel(AAssetManager *,
                                          const VadModelConfig &);
#endif
#if __OHOS__
template FireRedVadModel::FireRedVadModel(NativeResourceManager *,
                                          const VadModelConfig &);
#endif

}  // namespace sherpa_onnx
