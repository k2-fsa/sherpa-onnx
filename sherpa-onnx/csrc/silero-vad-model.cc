// sherpa-onnx/csrc/silero-vad-model.cc
//
// Copyright (c)  2023  Xiaomi Corporation

#include "sherpa-onnx/csrc/silero-vad-model.h"

#include <algorithm>
#include <array>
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

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/onnx-utils.h"
#include "sherpa-onnx/csrc/session.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

class SileroVadModel::Impl {
 public:
  explicit Impl(const VadModelConfig &config)
      : config_(config),
        env_(ORT_LOGGING_LEVEL_ERROR),
        sess_opts_(GetSessionOptions(config)),
        allocator_{},
        sample_rate_(16000) {
    sess_ = std::make_unique<Ort::Session>(
        env_, SHERPA_ONNX_TO_ORT_PATH(config.silero_vad.model), sess_opts_);
    Init(nullptr, 0);
  }

  template <typename Manager>
  Impl(Manager *mgr, const VadModelConfig &config)
      : config_(config),
        env_(ORT_LOGGING_LEVEL_ERROR),
        sess_opts_(GetSessionOptions(config)),
        allocator_{},
        sample_rate_(16000) {
    auto buf = ReadFile(mgr, config.silero_vad.model);
    Init(buf.data(), buf.size());
  }

  float Run(const float *samples, int32_t n, std::vector<Ort::Value> *states) {
    if (is_v5_) {
      return RunV5(samples, n, states);
    } else {
      return RunV4(samples, n, states);
    }
  }

  float Compute(const float *samples, int32_t n, VadModelState *state) {
    std::vector<Ort::Value> states;
    if (state->states.empty()) {
      InitStates(&states);
    } else {
      CopyFromModelState(*state, &states, allocator_);
    }

    float prob = Run(samples, n, &states);
    CopyToModelState(states, state);
    return prob;
  }

  bool IsSpeech(const float *samples, int32_t n, VadModelState *state) {
    if (n != WindowSize()) {
      SHERPA_ONNX_LOGE("n: %d != window_size: %d", n, WindowSize());
      SHERPA_ONNX_EXIT(-1);
    }

    float prob = Compute(samples, n, state);

    float threshold = config_.silero_vad.threshold;

    state->current_sample += config_.silero_vad.window_size;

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

    float neg_threshold = 0.0f;
    if (config_.silero_vad.neg_threshold < 0) {
      neg_threshold = std::max(threshold - 0.15f, 0.01f);
    } else {
      neg_threshold = std::max(config_.silero_vad.neg_threshold, 0.01f);
    }
    if ((prob > neg_threshold) && state->triggered) {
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

  int32_t WindowShift() const { return config_.silero_vad.window_size; }

  int32_t SampleRate() const { return sample_rate_; }

  int32_t WindowSize() const {
    return config_.silero_vad.window_size + window_overlap_;
  }

  int32_t MinSilenceDurationSamples() const { return min_silence_samples_; }

  int32_t MinSpeechDurationSamples() const { return min_speech_samples_; }

  void SetMinSilenceDuration(float s) {
    min_silence_samples_ = sample_rate_ * s;
  }

  void SetThreshold(float threshold) {
    config_.silero_vad.threshold = threshold;
  }

 private:
  void Init(void *model_data, size_t model_data_length) {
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
      SHERPA_ONNX_LOGE("Invalid VAD model sample rate: %d", sample_rate_);
      SHERPA_ONNX_EXIT(-1);
    }

    min_silence_samples_ =
        sample_rate_ * config_.silero_vad.min_silence_duration;
    min_speech_samples_ =
        sample_rate_ * config_.silero_vad.min_speech_duration;

    GetInputNames(sess_.get(), &input_names_, &input_names_ptr_);
    GetOutputNames(sess_.get(), &output_names_, &output_names_ptr_);

    if ((input_names_.size() == 4 && output_names_.size() == 3) ||
        IsExportedByK2Fsa()) {
      is_v5_ = false;

      CheckWindowSizeV4();
    } else if (input_names_.size() == 3 && output_names_.size() == 2) {
      is_v5_ = true;

      // Silero VAD v5 uses 64 samples of overlap at 16 kHz and 32 at 8 kHz.
      window_overlap_ = sample_rate_ == 8000 ? 32 : 64;

      int32_t expected_window_size = sample_rate_ == 8000 ? 256 : 512;
      if (config_.silero_vad.window_size == 512 && sample_rate_ == 8000) {
        config_.silero_vad.window_size = expected_window_size;
      }
      if (config_.silero_vad.window_size != expected_window_size) {
        SHERPA_ONNX_LOGE("For Silero VAD v5 at %d Hz, window_size must be %d",
                         sample_rate_, expected_window_size);
        SHERPA_ONNX_EXIT(-1);
      }
    } else {
      SHERPA_ONNX_LOGE("Unsupported silero vad model");
      SHERPA_ONNX_EXIT(-1);
    }

    Check();
  }

  // The state tensors a fresh stream starts from: zeros of the shape
  // the loaded model version expects.
  void InitStates(std::vector<Ort::Value> *states) {
    states->clear();
    if (is_v5_) {
      // 2 - number of LSTM layer
      // 1 - batch size
      // 128 - hidden dim
      std::array<int64_t, 3> shape{2, 1, 128};

      Ort::Value s = Ort::Value::CreateTensor<float>(allocator_, shape.data(),
                                                     shape.size());

      Fill<float>(&s, 0);
      states->push_back(std::move(s));
      return;
    }

    // v4: h and c, each
    // 2 - number of LSTM layer
    // 1 - batch size
    // 64 - hidden dim
    std::array<int64_t, 3> shape{2, 1, 64};

    states->reserve(2);
    for (int32_t i = 0; i != 2; ++i) {
      Ort::Value s = Ort::Value::CreateTensor<float>(allocator_, shape.data(),
                                                     shape.size());

      Fill<float>(&s, 0);
      states->push_back(std::move(s));
    }
  }

  void Check() const {
    if (is_v5_) {
      CheckV5();
    } else {
      CheckV4();
    }
  }

  bool IsExportedByK2Fsa() const {
    if (input_names_.size() == 3 && input_names_[0] == "x" &&
        input_names_[1] == "h" && input_names_[2] == "c" &&
        output_names_.size() == 3 && output_names_[0] == "prob" &&
        output_names_[1] == "new_h" && output_names_[2] == "new_c") {
      // this version is exported and maintained by us (k2-fsa)
      return true;
    }

    return false;
  }

  // Some v4 models, e.g., the one exported by us, accept only a fixed number of
  // samples. onnxruntime throws if we feed them a different number.
  void CheckWindowSizeV4() const {
    std::vector<int64_t> shape =
        sess_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();

    // The number of samples is not positive if the model accepts any number.
    if (shape.size() != 2 || shape[1] <= 0) {
      return;
    }

    if (config_.silero_vad.window_size != shape[1]) {
      SHERPA_ONNX_LOGE(
          "For the given silero VAD model, window_size must be %d. Given: %d",
          static_cast<int32_t>(shape[1]), config_.silero_vad.window_size);
      SHERPA_ONNX_EXIT(-1);
    }
  }

  void CheckV4() const {
    if (IsExportedByK2Fsa()) {
      return;
    }

    if (input_names_.size() != 4) {
      SHERPA_ONNX_LOGE("Expect 4 inputs. Given: %d",
                       static_cast<int32_t>(input_names_.size()));
      SHERPA_ONNX_EXIT(-1);
    }

    if (input_names_[0] != "input") {
      SHERPA_ONNX_LOGE("Input[0]: %s. Expected: input",
                       input_names_[0].c_str());
      SHERPA_ONNX_EXIT(-1);
    }

    if (input_names_[1] != "sr") {
      SHERPA_ONNX_LOGE("Input[1]: %s. Expected: sr", input_names_[1].c_str());
      SHERPA_ONNX_EXIT(-1);
    }

    if (input_names_[2] != "h") {
      SHERPA_ONNX_LOGE("Input[2]: %s. Expected: h", input_names_[2].c_str());
      SHERPA_ONNX_EXIT(-1);
    }

    if (input_names_[3] != "c") {
      SHERPA_ONNX_LOGE("Input[3]: %s. Expected: c", input_names_[3].c_str());
      SHERPA_ONNX_EXIT(-1);
    }

    // Now for outputs
    if (output_names_.size() != 3) {
      SHERPA_ONNX_LOGE("Expect 3 outputs. Given: %d",
                       static_cast<int32_t>(output_names_.size()));
      SHERPA_ONNX_EXIT(-1);
    }

    if (output_names_[0] != "output") {
      SHERPA_ONNX_LOGE("Output[0]: %s. Expected: output",
                       output_names_[0].c_str());
      SHERPA_ONNX_EXIT(-1);
    }

    if (output_names_[1] != "hn") {
      SHERPA_ONNX_LOGE("Output[1]: %s. Expected: sr", output_names_[1].c_str());
      SHERPA_ONNX_EXIT(-1);
    }

    if (output_names_[2] != "cn") {
      SHERPA_ONNX_LOGE("Output[2]: %s. Expected: sr", output_names_[2].c_str());
      SHERPA_ONNX_EXIT(-1);
    }
  }

  void CheckV5() const {
    if (input_names_.size() != 3) {
      SHERPA_ONNX_LOGE("Expect 3 inputs. Given: %d",
                       static_cast<int32_t>(input_names_.size()));
      SHERPA_ONNX_EXIT(-1);
    }

    if (input_names_[0] != "input") {
      SHERPA_ONNX_LOGE("Input[0]: %s. Expected: input",
                       input_names_[0].c_str());
      SHERPA_ONNX_EXIT(-1);
    }

    if (input_names_[1] != "state") {
      SHERPA_ONNX_LOGE("Input[1]: %s. Expected: state",
                       input_names_[1].c_str());
      SHERPA_ONNX_EXIT(-1);
    }

    if (input_names_[2] != "sr") {
      SHERPA_ONNX_LOGE("Input[2]: %s. Expected: sr", input_names_[2].c_str());
      SHERPA_ONNX_EXIT(-1);
    }

    // Now for outputs
    if (output_names_.size() != 2) {
      SHERPA_ONNX_LOGE("Expect 2 outputs. Given: %d",
                       static_cast<int32_t>(output_names_.size()));
      SHERPA_ONNX_EXIT(-1);
    }

    if (output_names_[0] != "output") {
      SHERPA_ONNX_LOGE("Output[0]: %s. Expected: output",
                       output_names_[0].c_str());
      SHERPA_ONNX_EXIT(-1);
    }

    if (output_names_[1] != "stateN") {
      SHERPA_ONNX_LOGE("Output[1]: %s. Expected: stateN",
                       output_names_[1].c_str());
      SHERPA_ONNX_EXIT(-1);
    }
  }

  float RunV5(const float *samples, int32_t n,
              std::vector<Ort::Value> *states) {
    auto memory_info =
        Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);

    std::array<int64_t, 2> x_shape = {1, n};

    Ort::Value x =
        Ort::Value::CreateTensor(memory_info, const_cast<float *>(samples), n,
                                 x_shape.data(), x_shape.size());

    int64_t sr_shape = 1;
    int64_t sr_value = sample_rate_;
    Ort::Value sr =
        Ort::Value::CreateTensor(memory_info, &sr_value, 1, &sr_shape, 1);

    std::array<Ort::Value, 3> inputs = {std::move(x), std::move((*states)[0]),
                                        std::move(sr)};

    auto out =
        sess_->Run({}, input_names_ptr_.data(), inputs.data(), inputs.size(),
                   output_names_ptr_.data(), output_names_ptr_.size());

    (*states)[0] = std::move(out[1]);

    float prob = out[0].GetTensorData<float>()[0];
    return prob;
  }

  float RunV4(const float *samples, int32_t n,
              std::vector<Ort::Value> *states) {
    auto memory_info =
        Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);

    std::array<int64_t, 2> x_shape = {1, n};

    Ort::Value x =
        Ort::Value::CreateTensor(memory_info, const_cast<float *>(samples), n,
                                 x_shape.data(), x_shape.size());

    int64_t sr_shape = 1;
    int64_t sr_value = sample_rate_;
    Ort::Value sr =
        Ort::Value::CreateTensor(memory_info, &sr_value, 1, &sr_shape, 1);

    std::vector<Ort::Value> inputs;
    inputs.reserve(input_names_.size());

    inputs.push_back(std::move(x));
    if (input_names_.size() == 4) {
      inputs.push_back(std::move(sr));
    }
    inputs.push_back(std::move((*states)[0]));
    inputs.push_back(std::move((*states)[1]));

    auto out =
        sess_->Run({}, input_names_ptr_.data(), inputs.data(), inputs.size(),
                   output_names_ptr_.data(), output_names_ptr_.size());

    (*states)[0] = std::move(out[1]);
    (*states)[1] = std::move(out[2]);

    float prob = out[0].GetTensorData<float>()[0];
    return prob;
  }

 private:
  VadModelConfig config_;

  Ort::Env env_;
  Ort::SessionOptions sess_opts_;
  Ort::AllocatorWithDefaultOptions allocator_;

  std::unique_ptr<Ort::Session> sess_;

  std::vector<std::string> input_names_;
  std::vector<const char *> input_names_ptr_;

  std::vector<std::string> output_names_;
  std::vector<const char *> output_names_ptr_;

  int32_t sample_rate_;
  int32_t min_silence_samples_ = 0;
  int32_t min_speech_samples_ = 0;

  int32_t window_overlap_ = 0;

  bool is_v5_ = false;
};

SileroVadModel::SileroVadModel(const VadModelConfig &config)
    : impl_(std::make_unique<Impl>(config)) {}

template <typename Manager>
SileroVadModel::SileroVadModel(Manager *mgr, const VadModelConfig &config)
    : impl_(std::make_unique<Impl>(mgr, config)) {}

SileroVadModel::~SileroVadModel() = default;

bool SileroVadModel::IsSpeech(const float *samples, int32_t n,
                              VadModelState *state) {
  return impl_->IsSpeech(samples, n, state);
}

int32_t SileroVadModel::WindowSize() const { return impl_->WindowSize(); }

int32_t SileroVadModel::SampleRate() const { return impl_->SampleRate(); }

int32_t SileroVadModel::WindowShift() const { return impl_->WindowShift(); }

int32_t SileroVadModel::MinSilenceDurationSamples() const {
  return impl_->MinSilenceDurationSamples();
}

int32_t SileroVadModel::MinSpeechDurationSamples() const {
  return impl_->MinSpeechDurationSamples();
}

void SileroVadModel::SetMinSilenceDuration(float s) {
  impl_->SetMinSilenceDuration(s);
}

void SileroVadModel::SetThreshold(float threshold) {
  impl_->SetThreshold(threshold);
}

float SileroVadModel::Compute(const float *samples, int32_t n,
                              VadModelState *state) {
  return impl_->Compute(samples, n, state);
}

#if __ANDROID_API__ >= 9
template SileroVadModel::SileroVadModel(AAssetManager *mgr,
                                        const VadModelConfig &config);
#endif

#if __OHOS__
template SileroVadModel::SileroVadModel(NativeResourceManager *mgr,
                                        const VadModelConfig &config);
#endif

}  // namespace sherpa_onnx
