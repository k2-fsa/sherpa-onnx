// sherpa-onnx/csrc/offline-transducer-nemo-model.cc
//
// Copyright (c)  2024  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-transducer-nemo-model.h"

#include <algorithm>
#include <array>
#include <memory>
#include <sstream>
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
#include "sherpa-onnx/csrc/offline-transducer-decoder.h"
#include "sherpa-onnx/csrc/onnx-utils.h"
#include "sherpa-onnx/csrc/session.h"
#include "sherpa-onnx/csrc/text-utils.h"
#include "sherpa-onnx/csrc/transpose.h"

#if SHERPA_ONNX_ENABLE_QNN
#include "sherpa-onnx/csrc/qnn/offline-nemo-transducer-encoder-qnn.h"
#endif

namespace sherpa_onnx {

// With a QNN encoder, the decoder and the joiner run on CPU.
static std::string OnnxProvider(const OfflineModelConfig &config) {
  return IsQnnTransducerEncoderOnly(config.transducer) ? "cpu"
                                                       : config.provider;
}

class OfflineTransducerNeMoModel::Impl {
 public:
  explicit Impl(const OfflineModelConfig &config)
      : config_(config),
        env_(ORT_LOGGING_LEVEL_ERROR),
        sess_opts_(GetSessionOptions(config.num_threads, OnnxProvider(config))),
        allocator_{} {
    bool qnn_encoder = IsQnnTransducerEncoderOnly(config.transducer);
    if (!qnn_encoder) {
      encoder_sess_ = std::make_unique<Ort::Session>(
          env_, SHERPA_ONNX_TO_ORT_PATH(config.transducer.encoder_filename),
          sess_opts_);
      InitEncoder(nullptr, 0);
    }

    decoder_sess_ = std::make_unique<Ort::Session>(
        env_, SHERPA_ONNX_TO_ORT_PATH(config.transducer.decoder_filename),
        sess_opts_);
    InitDecoder(nullptr, 0);

    if (qnn_encoder) {
      InitQnnEncoder();
    }

    joiner_sess_ = std::make_unique<Ort::Session>(
        env_, SHERPA_ONNX_TO_ORT_PATH(config.transducer.joiner_filename),
        sess_opts_);
    InitJoiner(nullptr, 0);
  }

  template <typename Manager>
  Impl(Manager *mgr, const OfflineModelConfig &config)
      : config_(config),
        env_(ORT_LOGGING_LEVEL_ERROR),
        sess_opts_(GetSessionOptions(config)),
        allocator_{} {
    {
      auto buf = ReadFile(mgr, config.transducer.encoder_filename);
      InitEncoder(buf.data(), buf.size());
    }

    {
      auto buf = ReadFile(mgr, config.transducer.decoder_filename);
      InitDecoder(buf.data(), buf.size());
    }

    {
      auto buf = ReadFile(mgr, config.transducer.joiner_filename);
      InitJoiner(buf.data(), buf.size());
    }
  }

  std::vector<Ort::Value> RunEncoder(Ort::Value features,
                                     Ort::Value features_length) {
#if SHERPA_ONNX_ENABLE_QNN
    if (qnn_encoder_) {
      return RunQnnEncoder(std::move(features), std::move(features_length));
    }
#endif

    // (B, T, C) -> (B, C, T)
    features = Transpose12(allocator_, &features);

    std::array<Ort::Value, 2> encoder_inputs = {std::move(features),
                                                std::move(features_length)};

    auto encoder_out = encoder_sess_->Run(
        {}, encoder_input_names_ptr_.data(), encoder_inputs.data(),
        encoder_inputs.size(), encoder_output_names_ptr_.data(),
        encoder_output_names_ptr_.size());

    return encoder_out;
  }

  std::pair<Ort::Value, std::vector<Ort::Value>> RunDecoder(
      Ort::Value targets, Ort::Value targets_length,
      std::vector<Ort::Value> states, Ort::Value mode_id) {
    std::vector<Ort::Value> decoder_inputs;
    decoder_inputs.reserve(2 + states.size() + has_decoder_mode_input_);

    decoder_inputs.push_back(std::move(targets));
    decoder_inputs.push_back(std::move(targets_length));

    for (auto &s : states) {
      decoder_inputs.push_back(std::move(s));
    }

    // Haas-ja-v1.5 adds this int32 input: 0 selects verbatim and 1 selects
    // intended. Other NeMo decoder graphs do not have the mode input.
    if (has_decoder_mode_input_) {
      decoder_inputs.push_back(std::move(mode_id));
    }

    auto decoder_out = decoder_sess_->Run(
        {}, decoder_input_names_ptr_.data(), decoder_inputs.data(),
        decoder_inputs.size(), decoder_output_names_ptr_.data(),
        decoder_output_names_ptr_.size());

    std::vector<Ort::Value> states_next;
    states_next.reserve(states.size());

    // decoder_out[0]: decoder_output
    // decoder_out[1]: decoder_output_length
    // decoder_out[2:] states_next

    for (int32_t i = 0; i != states.size(); ++i) {
      states_next.push_back(std::move(decoder_out[i + 2]));
    }

    // we discard decoder_out[1]
    return {std::move(decoder_out[0]), std::move(states_next)};
  }

  Ort::Value RunJoiner(Ort::Value encoder_out, Ort::Value decoder_out) {
    std::array<Ort::Value, 2> joiner_input = {std::move(encoder_out),
                                              std::move(decoder_out)};
    auto logit = joiner_sess_->Run({}, joiner_input_names_ptr_.data(),
                                   joiner_input.data(), joiner_input.size(),
                                   joiner_output_names_ptr_.data(),
                                   joiner_output_names_ptr_.size());

    return std::move(logit[0]);
  }

  std::vector<Ort::Value> GetDecoderInitStates(int32_t batch_size) {
    std::array<int64_t, 3> s0_shape{pred_rnn_layers_, batch_size,
                                    decoder_state_dim_};
    Ort::Value s0 = Ort::Value::CreateTensor<float>(allocator_, s0_shape.data(),
                                                    s0_shape.size());

    Fill<float>(&s0, 0);

    std::array<int64_t, 3> s1_shape{pred_rnn_layers_, batch_size,
                                    decoder_state_dim_};

    Ort::Value s1 = Ort::Value::CreateTensor<float>(allocator_, s1_shape.data(),
                                                    s1_shape.size());

    Fill<float>(&s1, 0);

    std::vector<Ort::Value> states;

    states.reserve(2);
    states.push_back(std::move(s0));
    states.push_back(std::move(s1));

    return states;
  }

  int32_t SubsamplingFactor() const { return subsampling_factor_; }
  int32_t VocabSize() const { return vocab_size_; }

  int32_t GetDecoderModeId(const std::string &mode) const {
    if (!has_decoder_mode_input_) {
      return 0;
    }

    if (mode.empty() || mode == "verbatim") {
      return 0;
    }

    if (mode == "intended") {
      return 1;
    }

    SHERPA_ONNX_LOGE(
        "Warning: unsupported decoder mode '%s'; using "
        "'verbatim'",
        mode.c_str());

    return 0;
  }

  bool HasDecoderModeInput() const { return has_decoder_mode_input_; }

  OrtAllocator *Allocator() { return allocator_; }

  std::string FeatureNormalizationMethod() const { return normalize_type_; }

  bool IsGigaAM() const { return is_giga_am_; }
  bool IsTDT() const { return is_tdt_; }

  int32_t FeatureDim() const { return feat_dim_; }

 private:
  void InitEncoder(void *model_data, size_t model_data_length) {
    if (model_data) {
      encoder_sess_ = std::make_unique<Ort::Session>(
          env_, model_data, model_data_length, sess_opts_);
    } else if (!encoder_sess_) {
      SHERPA_ONNX_LOGE(
          "Please pass model data or initialize the encoder session outside of "
          "this function");
      SHERPA_ONNX_EXIT(-1);
    }

    GetInputNames(encoder_sess_.get(), &encoder_input_names_,
                  &encoder_input_names_ptr_);

    GetOutputNames(encoder_sess_.get(), &encoder_output_names_,
                   &encoder_output_names_ptr_);

    ReadMetaData(encoder_sess_.get(), "encoder");
  }

  void InitQnnEncoder() {
    // A context binary has no metadata, so decoder.onnx carries what
    // encoder.onnx has otherwise.
    if (LookupCustomModelMetaData(decoder_sess_->GetModelMetadata(),
                                  "vocab_size", allocator_)
            .empty()) {
      SHERPA_ONNX_LOGE(
          "With a QNN encoder, decoder.onnx must have the metadata of "
          "encoder.onnx. Please add it to '%s'",
          config_.transducer.decoder_filename.c_str());
      SHERPA_ONNX_EXIT(-1);
    }

    ReadMetaData(decoder_sess_.get(), "decoder");

#if SHERPA_ONNX_ENABLE_QNN
    qnn_encoder_ = std::make_unique<OfflineNeMoTransducerEncoderQnn>(config_);
    feat_dim_ = qnn_encoder_->FeatureDim();
#else
    SHERPA_ONNX_LOGE("Please rebuild sherpa-onnx with QNN enabled");
    SHERPA_ONNX_EXIT(-1);
#endif
  }

#if SHERPA_ONNX_ENABLE_QNN
  std::vector<Ort::Value> RunQnnEncoder(Ort::Value features,
                                        Ort::Value features_length) {
    // (N, T, C)
    auto shape = features.GetTensorTypeAndShapeInfo().GetShape();
    int32_t batch_size = shape[0];
    const float *p = features.GetTensorData<float>();
    const int64_t *p_length = features_length.GetTensorData<int64_t>();
    int32_t dim = qnn_encoder_->EncoderDim();

    std::vector<std::vector<float>> outs(batch_size);  // each (dim, T')
    int64_t max_frames = 0;
    for (int32_t i = 0; i != batch_size; ++i) {
      outs[i] = qnn_encoder_->Run(p + i * shape[1] * shape[2], p_length[i]);
      max_frames = std::max<int64_t>(max_frames, outs[i].size() / dim);
    }

    std::array<int64_t, 3> out_shape{batch_size, dim, max_frames};
    Ort::Value out = Ort::Value::CreateTensor<float>(
        allocator_, out_shape.data(), out_shape.size());
    Fill<float>(&out, 0);

    std::array<int64_t, 1> length_shape{batch_size};
    Ort::Value out_length = Ort::Value::CreateTensor<int64_t>(
        allocator_, length_shape.data(), length_shape.size());

    float *q = out.GetTensorMutableData<float>();
    for (int32_t i = 0; i != batch_size; ++i) {
      int64_t n = outs[i].size() / dim;
      out_length.GetTensorMutableData<int64_t>()[i] = n;
      for (int32_t d = 0; d != dim; ++d, q += max_frames) {
        std::copy_n(outs[i].data() + d * n, n, q);
      }
    }

    std::vector<Ort::Value> ans;
    ans.push_back(std::move(out));
    ans.push_back(std::move(out_length));

    return ans;
  }
#endif

  void ReadMetaData(Ort::Session *sess, const char *name) {
    Ort::ModelMetadata meta_data = sess->GetModelMetadata();
    if (config_.debug) {
      std::ostringstream os;
      os << "---" << name << "---\n";
      PrintModelMetadata(os, meta_data);
#if __OHOS__
      SHERPA_ONNX_LOGE("%{public}s\n", os.str().c_str());
#else
      SHERPA_ONNX_LOGE("%s\n", os.str().c_str());
#endif
    }

    Ort::AllocatorWithDefaultOptions allocator;  // used in the macro below
    SHERPA_ONNX_READ_META_DATA(vocab_size_, "vocab_size");

    // need to increase by 1 since the blank token is not included in computing
    // vocab_size in NeMo.
    vocab_size_ += 1;

    SHERPA_ONNX_READ_META_DATA(subsampling_factor_, "subsampling_factor");
    SHERPA_ONNX_READ_META_DATA_STR_ALLOW_EMPTY(normalize_type_,
                                               "normalize_type");
    SHERPA_ONNX_READ_META_DATA(pred_rnn_layers_, "pred_rnn_layers");
    SHERPA_ONNX_READ_META_DATA(pred_hidden_, "pred_hidden");

    // The two decoder states are (pred_rnn_layers, N, decoder_state_dim).
    // For an LSTM prediction network decoder_state_dim is pred_hidden.
    // Models with another prediction network (e.g., Haas-ja-v1.0, whose
    // prediction network uses Kimi Delta Attention) set it in the metadata.
    SHERPA_ONNX_READ_META_DATA_WITH_DEFAULT(decoder_state_dim_,
                                            "decoder_state_dim", pred_hidden_);
    SHERPA_ONNX_READ_META_DATA_WITH_DEFAULT(is_tdt_, "is_tdt", 0);
    SHERPA_ONNX_READ_META_DATA_WITH_DEFAULT(is_giga_am_, "is_giga_am", 0);
    SHERPA_ONNX_READ_META_DATA_WITH_DEFAULT(feat_dim_, "feat_dim", -1);

    if (normalize_type_ == "NA") {
      normalize_type_ = "";
    }

    std::string url;
    SHERPA_ONNX_READ_META_DATA_STR_ALLOW_EMPTY(url, "url");
    if (url.find("tdt") != std::string::npos) {
      is_tdt_ = 1;
    }
  }

  void InitDecoder(void *model_data, size_t model_data_length) {
    if (model_data) {
      decoder_sess_ = std::make_unique<Ort::Session>(
          env_, model_data, model_data_length, sess_opts_);
    } else if (!decoder_sess_) {
      SHERPA_ONNX_LOGE(
          "Please pass model data or initialize the decoder session outside of "
          "this function");
      SHERPA_ONNX_EXIT(-1);
    }

    GetInputNames(decoder_sess_.get(), &decoder_input_names_,
                  &decoder_input_names_ptr_);

    // Haas-ja-v1.5 adds a mode input after the target, target-length, and
    // recurrent-state inputs. Other NeMo decoder graphs omit this input.
    auto mode_it = std::find(decoder_input_names_.begin(),
                             decoder_input_names_.end(), "mode");
    if (mode_it != decoder_input_names_.end()) {
      if (mode_it + 1 != decoder_input_names_.end()) {
        SHERPA_ONNX_LOGE("Decoder input 'mode' must be the final input");
        SHERPA_ONNX_EXIT(-1);
      }
      has_decoder_mode_input_ = true;
    }

    GetOutputNames(decoder_sess_.get(), &decoder_output_names_,
                   &decoder_output_names_ptr_);
  }

  void InitJoiner(void *model_data, size_t model_data_length) {
    if (model_data) {
      joiner_sess_ = std::make_unique<Ort::Session>(
          env_, model_data, model_data_length, sess_opts_);
    } else if (!joiner_sess_) {
      SHERPA_ONNX_LOGE(
          "Please pass model data or initialize the joiner session outside of "
          "this function");
      SHERPA_ONNX_EXIT(-1);
    }

    GetInputNames(joiner_sess_.get(), &joiner_input_names_,
                  &joiner_input_names_ptr_);

    GetOutputNames(joiner_sess_.get(), &joiner_output_names_,
                   &joiner_output_names_ptr_);

    auto shape = joiner_sess_->GetOutputTypeInfo(0)
                     .GetTensorTypeAndShapeInfo()
                     .GetShape();
    int32_t output_size = shape.back();
    if (is_tdt_) {
      if (vocab_size_ == output_size) {
        SHERPA_ONNX_LOGE("It is not a TDT model!");
        SHERPA_ONNX_EXIT(-1);
      }

      if (config_.debug) {
        SHERPA_ONNX_LOGE("TDT model. vocab_size: %d, num_durations: %d",
                         vocab_size_, output_size - vocab_size_);
      }
    } else if (vocab_size_ != output_size) {
      SHERPA_ONNX_LOGE("vocab_size: %d != output_size: %d", vocab_size_,
                       output_size);
      SHERPA_ONNX_EXIT(-1);
    }
  }

 private:
  OfflineModelConfig config_;
  Ort::Env env_;
  Ort::SessionOptions sess_opts_;
  Ort::AllocatorWithDefaultOptions allocator_;

#if SHERPA_ONNX_ENABLE_QNN
  std::unique_ptr<OfflineNeMoTransducerEncoderQnn> qnn_encoder_;
#endif
  std::unique_ptr<Ort::Session> encoder_sess_;
  std::unique_ptr<Ort::Session> decoder_sess_;
  std::unique_ptr<Ort::Session> joiner_sess_;

  std::vector<std::string> encoder_input_names_;
  std::vector<const char *> encoder_input_names_ptr_;

  std::vector<std::string> encoder_output_names_;
  std::vector<const char *> encoder_output_names_ptr_;

  std::vector<std::string> decoder_input_names_;
  std::vector<const char *> decoder_input_names_ptr_;

  std::vector<std::string> decoder_output_names_;
  std::vector<const char *> decoder_output_names_ptr_;

  std::vector<std::string> joiner_input_names_;
  std::vector<const char *> joiner_input_names_ptr_;

  std::vector<std::string> joiner_output_names_;
  std::vector<const char *> joiner_output_names_ptr_;

  int32_t vocab_size_ = 0;
  int32_t subsampling_factor_ = 8;
  std::string normalize_type_;
  int32_t pred_rnn_layers_ = -1;
  int32_t pred_hidden_ = -1;
  int32_t decoder_state_dim_ = -1;
  bool has_decoder_mode_input_ = false;
  int32_t is_giga_am_ = 0;
  int32_t is_tdt_ = 0;

  // giga am uses 64
  // parakeet-tdt-0.6b-v2 uses 128
  // others use 80
  int32_t feat_dim_ = -1;  // -1 means to use default values.
};

OfflineTransducerNeMoModel::OfflineTransducerNeMoModel(
    const OfflineModelConfig &config)
    : impl_(std::make_unique<Impl>(config)) {}

template <typename Manager>
OfflineTransducerNeMoModel::OfflineTransducerNeMoModel(
    Manager *mgr, const OfflineModelConfig &config)
    : impl_(std::make_unique<Impl>(mgr, config)) {}

OfflineTransducerNeMoModel::~OfflineTransducerNeMoModel() = default;

std::vector<Ort::Value> OfflineTransducerNeMoModel::RunEncoder(
    Ort::Value features, Ort::Value features_length) const {
  return impl_->RunEncoder(std::move(features), std::move(features_length));
}

std::pair<Ort::Value, std::vector<Ort::Value>>
OfflineTransducerNeMoModel::RunDecoder(Ort::Value targets,
                                       Ort::Value targets_length,
                                       std::vector<Ort::Value> states,
                                       Ort::Value mode_id
                                       /*= Ort::Value{nullptr}*/) const {
  return impl_->RunDecoder(std::move(targets), std::move(targets_length),
                           std::move(states), std::move(mode_id));
}

bool OfflineTransducerNeMoModel::HasDecoderModeInput() const {
  return impl_->HasDecoderModeInput();
}

int32_t OfflineTransducerNeMoModel::GetDecoderModeId(
    const std::string &mode) const {
  return impl_->GetDecoderModeId(mode);
}

std::vector<Ort::Value> OfflineTransducerNeMoModel::GetDecoderInitStates(
    int32_t batch_size) const {
  return impl_->GetDecoderInitStates(batch_size);
}

Ort::Value OfflineTransducerNeMoModel::RunJoiner(Ort::Value encoder_out,
                                                 Ort::Value decoder_out) const {
  return impl_->RunJoiner(std::move(encoder_out), std::move(decoder_out));
}

int32_t OfflineTransducerNeMoModel::SubsamplingFactor() const {
  return impl_->SubsamplingFactor();
}

int32_t OfflineTransducerNeMoModel::VocabSize() const {
  return impl_->VocabSize();
}

OrtAllocator *OfflineTransducerNeMoModel::Allocator() const {
  return impl_->Allocator();
}

std::string OfflineTransducerNeMoModel::FeatureNormalizationMethod() const {
  return impl_->FeatureNormalizationMethod();
}

bool OfflineTransducerNeMoModel::IsGigaAM() const { return impl_->IsGigaAM(); }

bool OfflineTransducerNeMoModel::IsTDT() const { return impl_->IsTDT(); }

int32_t OfflineTransducerNeMoModel::FeatureDim() const {
  return impl_->FeatureDim();
}

#if __ANDROID_API__ >= 9
template OfflineTransducerNeMoModel::OfflineTransducerNeMoModel(
    AAssetManager *mgr, const OfflineModelConfig &config);
#endif

#if __OHOS__
template OfflineTransducerNeMoModel::OfflineTransducerNeMoModel(
    NativeResourceManager *mgr, const OfflineModelConfig &config);
#endif

}  // namespace sherpa_onnx
