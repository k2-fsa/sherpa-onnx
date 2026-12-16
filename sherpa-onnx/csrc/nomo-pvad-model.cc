// sherpa-onnx/csrc/nomo-pvad-model.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/nomo-pvad-model.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <sstream>
#include <stdexcept>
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
#include "sherpa-onnx/csrc/features.h"
#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/onnx-utils.h"
#include "sherpa-onnx/csrc/session.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

class NomoPvadModel::Impl {
 public:
  explicit Impl(const VadModelConfig &config)
      : config_(config),
        env_(ORT_LOGGING_LEVEL_ERROR),
        sess_opts_(GetSessionOptions(config)) {
    sess_ = std::make_unique<Ort::Session>(
        env_, SHERPA_ONNX_TO_ORT_PATH(config.nomo_pvad.model), sess_opts_);
    Init(nullptr, 0, [](const std::string &p) { return ReadFile(p); });
  }

  template <typename Manager>
  Impl(Manager *mgr, const VadModelConfig &config)
      : config_(config),
        env_(ORT_LOGGING_LEVEL_ERROR),
        sess_opts_(GetSessionOptions(config)) {
    auto buf = ReadFile(mgr, config.nomo_pvad.model);
    Init(buf.data(), buf.size(),
         [mgr](const std::string &p) { return ReadFile(mgr, p); });
  }

  int32_t SampleRate() const { return sample_rate_; }

  bool IsSpeech(const float *samples, int32_t n, VadModelState *state) {
    return UpdateState(Compute(samples, n, state), state);
  }

  float Compute(const float *samples, int32_t n, VadModelState *state) {
    if (n != WindowSize()) {
      throw std::invalid_argument("NOMO-PVAD requires one model chunk");
    }
    AppendSamples(samples, n, state);
    return RunOnWindow(*state);
  }

  int32_t WindowSize() const { return chunk_samples_; }

  int32_t WindowShift() const { return chunk_samples_; }

  int32_t MinSilenceDurationSamples() const { return min_silence_samples_; }

  int32_t MinSpeechDurationSamples() const { return min_speech_samples_; }

  void SetMinSilenceDuration(float s) {
    min_silence_samples_ = sample_rate_ * s;
  }

  void SetThreshold(float threshold) {
    config_.nomo_pvad.threshold = threshold;
    float neg = config_.nomo_pvad.neg_threshold;
    if (neg < 0) {
      neg_threshold_ = std::max(threshold - 0.15f, 0.01f);
    } else {
      neg_threshold_ = neg;
    }
  }

 private:
  using FileReader = std::function<std::vector<char>(const std::string &)>;

  void Init(void *model_data, size_t model_data_length,
            const FileReader &reader) {
    if (model_data) {
      sess_ = std::make_unique<Ort::Session>(env_, model_data,
                                             model_data_length, sess_opts_);
    } else if (!sess_) {
      SHERPA_ONNX_LOGE(
          "Please pass model data or initialize the session outside of "
          "this function");
      SHERPA_ONNX_EXIT(-1);
    }

    GetInputNames(sess_.get(), &input_names_, &input_names_ptr_);
    GetOutputNames(sess_.get(), &output_names_, &output_names_ptr_);

    Check(reader);

    min_silence_samples_ =
        sample_rate_ * config_.nomo_pvad.min_silence_duration;
    min_speech_samples_ = sample_rate_ * config_.nomo_pvad.min_speech_duration;

    SetThreshold(config_.nomo_pvad.threshold);
  }

  void Check(const FileReader &reader) {
    Ort::ModelMetadata meta_data = sess_->GetModelMetadata();
    if (config_.debug) {
      std::ostringstream os;
      os << "---nomo-pvad---\n";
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
          "Please use a nomo-pvad.onnx that contains the meta data read by "
          "sherpa-onnx.\nSee "
          "https://k2-fsa.github.io/sherpa/onnx/vad/nomo-pvad.html\n"
          "for the downloadable model files and for how to export them "
          "from https://huggingface.co/TuyaNomo/nomo-pvad");
      SHERPA_ONNX_EXIT(-1);
    }

    if (model_type != "nomo-pvad") {
      SHERPA_ONNX_LOGE("Expect model type 'nomo-pvad', given '%s'",
                       model_type.c_str());
      SHERPA_ONNX_EXIT(-1);
    }

    SHERPA_ONNX_READ_META_DATA_WITH_DEFAULT(sample_rate_, "sample_rate", 16000);
    if (sample_rate_ != 16000) {
      SHERPA_ONNX_LOGE("Expected sample rate 16000. Given: %d", sample_rate_);
      SHERPA_ONNX_EXIT(-1);
    }

    SHERPA_ONNX_READ_META_DATA(feature_dim_, "feature_dim");
    SHERPA_ONNX_READ_META_DATA(chunk_samples_, "chunk_samples");
    SHERPA_ONNX_READ_META_DATA_WITH_DEFAULT(window_samples_, "window_samples",
                                            38400);
    SHERPA_ONNX_READ_META_DATA_WITH_DEFAULT(spk_embed_dim_, "spk_embed_dim",
                                            192);

    if (feature_dim_ != 80) {
      SHERPA_ONNX_LOGE("Expected feature dim 80. Given: %d", feature_dim_);
      SHERPA_ONNX_EXIT(-1);
    }

    if (chunk_samples_ <= 0) {
      SHERPA_ONNX_LOGE("Invalid chunk_samples: %d", chunk_samples_);
      SHERPA_ONNX_EXIT(-1);
    }

    if (window_samples_ < chunk_samples_) {
      SHERPA_ONNX_LOGE(
          "window_samples (%d) must not be smaller than chunk_samples (%d)",
          window_samples_, chunk_samples_);
      SHERPA_ONNX_EXIT(-1);
    }

    std::string feature_normalize_type;
    SHERPA_ONNX_READ_META_DATA_STR_WITH_DEFAULT(feature_normalize_type,
                                                "feature_normalize_type", "");
    if (!feature_normalize_type.empty() &&
        feature_normalize_type != "global-mean") {
      SHERPA_ONNX_LOGE("Unsupported feature_normalize_type: %s",
                       feature_normalize_type.c_str());
      SHERPA_ONNX_EXIT(-1);
    }
    subtract_global_mean_ = feature_normalize_type == "global-mean";

    ResolveTargetSpeakerEmbedding(reader);

    // Check the order of the model inputs so that we can fill them in the
    // right order below.
    spk_emb_index_ = -1;
    fbank_index_ = -1;
    for (int32_t i = 0; i != static_cast<int32_t>(input_names_.size()); ++i) {
      if (input_names_[i] == "spk_emb") {
        spk_emb_index_ = i;
      } else if (input_names_[i] == "fbank") {
        fbank_index_ = i;
      }
    }

    if (spk_emb_index_ < 0 || fbank_index_ < 0) {
      SHERPA_ONNX_LOGE(
          "Expect the model to have 'spk_emb' and 'fbank' as inputs. Given:");
      for (const auto &n : input_names_) {
        SHERPA_ONNX_LOGE("  %s", n.c_str());
      }
      SHERPA_ONNX_EXIT(-1);
    }
  }

  void ResolveTargetSpeakerEmbedding(const FileReader &reader) {
    const auto &cfg = config_.nomo_pvad;

    if (!cfg.speaker_embedding.empty()) {
      spk_emb_ = cfg.speaker_embedding;
    } else if (!cfg.speaker_embedding_file.empty()) {
      auto buf = reader(cfg.speaker_embedding_file);
      std::string text(buf.begin(), buf.end());
      if (!SplitStringToFloats(text, ", \t\r\n", /*omit_empty*/ true,
                               &spk_emb_)) {
        throw std::runtime_error(
            "Failed to parse the enrollment embedding from '" +
            cfg.speaker_embedding_file + "'");
      }
    } else {
      throw std::runtime_error(
          "Please provide the enrollment embedding of the target speaker");
    }

    if (static_cast<int32_t>(spk_emb_.size()) != spk_embed_dim_) {
      throw std::runtime_error(
          "Expected a " + std::to_string(spk_embed_dim_) +
          "-d enrollment embedding. Given: " + std::to_string(spk_emb_.size()) +
          ". Please use the same speaker embedding model that nomo-pvad was "
          "trained with, i.e., 3d-speaker ERes2NetV2");
    }

    // The FiLM layer starts with a LayerNorm, so the model is scale
    // invariant. Normalizing anyway keeps the numbers well behaved.
    float sum = 0;
    for (float f : spk_emb_) {
      sum += f * f;
    }

    float norm = std::sqrt(sum);
    if (!std::isfinite(norm) || norm <= 0) {
      throw std::runtime_error(
          "Expected a finite nonzero enrollment embedding");
    }

    for (auto &f : spk_emb_) {
      f /= norm;
    }
  }

  void AppendSamples(const float *samples, int32_t n,
                     VadModelState *state) const {
    auto &buffer = state->nomo_buffer;
    if (buffer.empty()) {
      buffer.resize(window_samples_);
    }

    // Each stream owns its ring. Copy at most two spans, including on wrap.
    int32_t pos = (state->nomo_oldest + state->nomo_keep) % window_samples_;
    int32_t first = std::min(n, window_samples_ - pos);
    std::copy_n(samples, first, buffer.begin() + pos);
    std::copy_n(samples + first, n - first, buffer.begin());

    int32_t total = state->nomo_keep + n;
    state->nomo_keep = std::min(total, window_samples_);
    if (total > window_samples_) {
      state->nomo_oldest =
          (state->nomo_oldest + total - window_samples_) % window_samples_;
    }
  }

  float RunOnWindow(const VadModelState &state) {
    const auto &buffer = state.nomo_buffer;
    int32_t keep = state.nomo_keep;
    int32_t oldest = state.nomo_oldest;
    std::vector<float> waveform(keep);
    int32_t first = std::min(keep, window_samples_ - oldest);
    std::copy_n(buffer.begin() + oldest, first, waveform.begin());
    std::copy_n(buffer.begin(), keep - first, waveform.begin() + first);

    // Compute features for the whole window. A fresh extractor is used
    // because every window is scored independently.
    FeatureExtractorConfig feat_config;
    feat_config.sampling_rate = sample_rate_;
    feat_config.feature_dim = feature_dim_;
    feat_config.normalize_samples = true;
    // The model was trained with torchaudio.compliance.kaldi.fbank, whose
    // defaults differ from FeatureExtractorConfig in two places:
    //   - snip_edges is True
    //   - high_freq is 0, i.e., Nyquist, instead of Nyquist - 400
    feat_config.snip_edges = true;
    feat_config.high_freq = 0.5f * sample_rate_;

    FeatureExtractor extractor(feat_config);
    extractor.AcceptWaveform(sample_rate_, waveform.data(),
                             static_cast<int32_t>(waveform.size()));

    int32_t num_frames = extractor.NumFramesReady();
    if (num_frames <= 0) {
      return 0.0f;
    }

    std::vector<float> features = extractor.GetFrames(0, num_frames);

    if (subtract_global_mean_) {
      SubtractGlobalMean(features.data(), num_frames, feature_dim_);
    }

    // The ERes2NetV2 trunk downsamples time by 8 and the chunk head averages
    // every 2 trunk frames, so the number of fbank frames must be a multiple
    // of 16. Zero-pad the tail, exactly like the reference implementation.
    int32_t num_chunks = (num_frames + 15) / 16;
    int32_t num_padded_frames = num_chunks * 16;
    features.resize(static_cast<size_t>(num_padded_frames) * feature_dim_,
                    0.0f);

    auto memory_info =
        Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);

    std::array<int64_t, 3> fbank_shape{1, num_padded_frames, feature_dim_};
    Ort::Value fbank = Ort::Value::CreateTensor<float>(
        memory_info, features.data(), features.size(), fbank_shape.data(),
        fbank_shape.size());

    std::array<int64_t, 2> emb_shape{1, spk_embed_dim_};
    Ort::Value spk_emb = Ort::Value::CreateTensor<float>(
        memory_info, spk_emb_.data(), spk_emb_.size(), emb_shape.data(),
        emb_shape.size());

    std::vector<Ort::Value> inputs(input_names_.size());
    inputs[spk_emb_index_] = std::move(spk_emb);
    inputs[fbank_index_] = std::move(fbank);

    auto out =
        sess_->Run({}, input_names_ptr_.data(), inputs.data(), inputs.size(),
                   output_names_ptr_.data(), output_names_ptr_.size());

    const float *p = out[0].GetTensorData<float>();
    auto shape = out[0].GetTensorTypeAndShapeInfo().GetShape();
    if (shape.size() != 3 || shape[0] != 1 || shape[2] != 2) {
      throw std::runtime_error("Expected NOMO-PVAD logits of shape [1, T, 2]");
    }
    int64_t num_chunks_in_output = shape[1];

    if (num_chunks_in_output < 1) {
      return 0.0f;
    }

    // Class 1 is the target speaker. Use a numerically stable softmax.
    const float *last = p + (num_chunks_in_output - 1) * 2;
    float a = last[0];
    float b = last[1];
    float m = std::max(a, b);
    float ea = std::exp(a - m);
    float eb = std::exp(b - m);
    return eb / (ea + eb);
  }

  bool UpdateState(float prob, VadModelState *state) const {
    const int64_t start = state->current_sample;
    state->current_sample += chunk_samples_;

    if (prob >= config_.nomo_pvad.threshold) {
      state->temp_end = 0;
      if (!state->triggered) {
        if (!state->nomo_has_candidate) {
          state->temp_start = start;
          state->nomo_has_candidate = true;
        }
        // Include the first chunk even when it starts at sample zero.
        state->triggered =
            state->current_sample - state->temp_start >= min_speech_samples_;
      }
      return state->triggered;
    }

    if (state->triggered) {
      if (prob >= neg_threshold_) {
        state->temp_end = 0;
        return true;
      }
      if (state->temp_end == 0) {
        state->temp_end = start;
      }
      if (state->current_sample - state->temp_end < min_silence_samples_) {
        return true;
      }
    }

    state->temp_start = 0;
    state->temp_end = 0;
    state->nomo_has_candidate = false;
    state->triggered = false;
    return false;
  }

  static void SubtractGlobalMean(float *p, int32_t num_frames,
                                 int32_t feat_dim) {
    auto m = Eigen::Map<
        Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
        p, num_frames, feat_dim);

    m = m.rowwise() - m.colwise().mean();
  }

 private:
  VadModelConfig config_;

  Ort::Env env_;
  Ort::SessionOptions sess_opts_;

  std::unique_ptr<Ort::Session> sess_;

  std::vector<std::string> input_names_;
  std::vector<const char *> input_names_ptr_;

  std::vector<std::string> output_names_;
  std::vector<const char *> output_names_ptr_;

  int32_t sample_rate_ = 16000;

  int32_t feature_dim_ = 80;
  int32_t chunk_samples_ = 2560;
  int32_t window_samples_ = 38400;
  int32_t spk_embed_dim_ = 192;

  int32_t spk_emb_index_ = 0;
  int32_t fbank_index_ = 1;

  bool subtract_global_mean_ = true;

  std::vector<float> spk_emb_;

  int32_t min_silence_samples_ = 0;
  int32_t min_speech_samples_ = 0;

  float neg_threshold_ = 0.55f;
};

NomoPvadModel::NomoPvadModel(const VadModelConfig &config)
    : impl_(std::make_unique<Impl>(config)) {}

template <typename Manager>
NomoPvadModel::NomoPvadModel(Manager *mgr, const VadModelConfig &config)
    : impl_(std::make_unique<Impl>(mgr, config)) {}

NomoPvadModel::~NomoPvadModel() = default;

int32_t NomoPvadModel::SampleRate() const { return impl_->SampleRate(); }

bool NomoPvadModel::IsSpeech(const float *samples, int32_t n,
                             VadModelState *state) {
  return impl_->IsSpeech(samples, n, state);
}

float NomoPvadModel::Compute(const float *samples, int32_t n,
                             VadModelState *state) {
  return impl_->Compute(samples, n, state);
}

int32_t NomoPvadModel::WindowSize() const { return impl_->WindowSize(); }

int32_t NomoPvadModel::WindowShift() const { return impl_->WindowShift(); }

int32_t NomoPvadModel::MinSilenceDurationSamples() const {
  return impl_->MinSilenceDurationSamples();
}

int32_t NomoPvadModel::MinSpeechDurationSamples() const {
  return impl_->MinSpeechDurationSamples();
}

void NomoPvadModel::SetMinSilenceDuration(float s) {
  impl_->SetMinSilenceDuration(s);
}

void NomoPvadModel::SetThreshold(float threshold) {
  impl_->SetThreshold(threshold);
}

#if __ANDROID_API__ >= 9
template NomoPvadModel::NomoPvadModel(AAssetManager *mgr,
                                      const VadModelConfig &config);
#endif

#if __OHOS__
template NomoPvadModel::NomoPvadModel(NativeResourceManager *mgr,
                                      const VadModelConfig &config);
#endif

}  // namespace sherpa_onnx
