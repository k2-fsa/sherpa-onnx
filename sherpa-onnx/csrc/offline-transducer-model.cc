// sherpa-onnx/csrc/offline-transducer-model.cc
//
// Copyright (c)  2023  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-transducer-model.h"

#include <algorithm>
#include <memory>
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

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/offline-transducer-decoder.h"
#include "sherpa-onnx/csrc/onnx-utils.h"
#include "sherpa-onnx/csrc/session.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

namespace {

Ort::Value CastIntTensor(Ort::Value tensor,
                         ONNXTensorElementDataType target_type,
                         OrtAllocator *allocator) {
  auto info = tensor.GetTensorTypeAndShapeInfo();
  auto source_type = info.GetElementType();
  auto shape = info.GetShape();
  if (source_type == target_type) {
    return tensor;
  }

  switch (source_type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
      break;
    default:
      SHERPA_ONNX_LOGE("Expected int32 or int64 source tensor. Given %d",
                       static_cast<int32_t>(source_type));
      SHERPA_ONNX_EXIT(-1);
  }

  size_t n = info.GetElementCount();
  switch (target_type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: {
      Ort::Value ans = Ort::Value::CreateTensor<int32_t>(
          allocator, shape.data(), shape.size());
      int32_t *dst = ans.GetTensorMutableData<int32_t>();
      const int64_t *src = tensor.GetTensorData<int64_t>();
      for (size_t i = 0; i != n; ++i) {
        dst[i] = static_cast<int32_t>(src[i]);
      }
      return ans;
    }
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: {
      Ort::Value ans = Ort::Value::CreateTensor<int64_t>(
          allocator, shape.data(), shape.size());
      int64_t *dst = ans.GetTensorMutableData<int64_t>();
      const int32_t *src = tensor.GetTensorData<int32_t>();
      for (size_t i = 0; i != n; ++i) {
        dst[i] = src[i];
      }
      return ans;
    }
    default:
      SHERPA_ONNX_LOGE("Expected int32 or int64 target tensor. Given %d",
                       static_cast<int32_t>(target_type));
      SHERPA_ONNX_EXIT(-1);
      return Ort::Value{nullptr};  // unreachable
  }
}

void ValidateIntTensorType(ONNXTensorElementDataType type, const char *name) {
  if (type != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 &&
      type != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
    SHERPA_ONNX_LOGE("%s should be int32 or int64. Given %d", name,
                     static_cast<int32_t>(type));
    SHERPA_ONNX_EXIT(-1);
  }
}

}  // namespace

class OfflineTransducerModel::Impl {
 public:
  explicit Impl(const OfflineModelConfig &config)
      : config_(config),
        env_(ORT_LOGGING_LEVEL_ERROR),
        sess_opts_(GetSessionOptions(config)),
        allocator_{} {
    encoder_sess_ = std::make_unique<Ort::Session>(
        env_, SHERPA_ONNX_TO_ORT_PATH(config.transducer.encoder_filename),
        sess_opts_);
    InitEncoder(nullptr, 0);

    decoder_sess_ = std::make_unique<Ort::Session>(
        env_, SHERPA_ONNX_TO_ORT_PATH(config.transducer.decoder_filename),
        sess_opts_);
    InitDecoder(nullptr, 0);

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

  std::pair<Ort::Value, Ort::Value> RunEncoder(Ort::Value features,
                                               Ort::Value features_length) {
    features_length =
        CastIntTensor(std::move(features_length), encoder_input_length_type_,
                      Allocator());
    std::array<Ort::Value, 2> encoder_inputs = {std::move(features),
                                                std::move(features_length)};

    auto encoder_out = encoder_sess_->Run(
        {}, encoder_input_names_ptr_.data(), encoder_inputs.data(),
        encoder_inputs.size(), encoder_output_names_ptr_.data(),
        encoder_output_names_ptr_.size());
    return {std::move(encoder_out[0]),
            CastIntTensor(std::move(encoder_out[1]),
                          ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, Allocator())};
  }

  Ort::Value RunDecoder(Ort::Value decoder_input, Ort::Value *state) {
    decoder_input = CastIntTensor(std::move(decoder_input), decoder_input_type_,
                                  Allocator());
    std::array<Ort::Value, 2> inputs{std::move(decoder_input),
                                     Ort::Value{nullptr}};
    if (hidden_size_ != 0) {
      if (!state) {
        throw std::invalid_argument(
            "TinyASR requires a per-stream decoder state");
      }

      if (!*state) {
        const std::array<int64_t, 3> shape{1, 2, hidden_size_};
        *state = Ort::Value::CreateTensor<float>(Allocator(), shape.data(),
                                                 shape.size());
        std::fill_n(state->GetTensorMutableData<float>(), 2 * hidden_size_,
                    0.f);
      }

      inputs[1] = std::move(*state);
    }

    auto outputs = decoder_sess_->Run({}, decoder_input_names_ptr_.data(),
                                      inputs.data(), hidden_size_ ? 2 : 1,
                                      decoder_output_names_ptr_.data(),
                                      decoder_output_names_ptr_.size());
    if (hidden_size_) {
      *state = std::move(outputs[1]);
    }
    return std::move(outputs[0]);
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

  bool RequiresGreedySearch() const {
    return is_tiny_asr_ || num_durations_ != 0;
  }

  bool SupportBatchProcessing() const {
    // Padding can change TinyASR Zipformer predictions. Only the stateless
    // TDT (Zapformer) supports padded batches among TinyASR models.
    return !is_tiny_asr_ || (num_durations_ != 0 && hidden_size_ == 0);
  }

  int32_t NumDurations() const { return num_durations_; }
  int32_t VocabSize() const { return vocab_size_; }
  int32_t ContextSize() const { return context_size_; }
  int32_t SubsamplingFactor() const { return 4; }
  OrtAllocator *Allocator() { return allocator_; }

  Ort::Value BuildDecoderInput(
      const std::vector<OfflineTransducerDecoderResult> &results,
      int32_t end_index) {
    assert(end_index <= results.size());

    int32_t batch_size = end_index;
    int32_t context_size = ContextSize();
    std::array<int64_t, 2> shape{batch_size, context_size};

    Ort::Value decoder_input = Ort::Value::CreateTensor<int64_t>(
        Allocator(), shape.data(), shape.size());
    int64_t *p = decoder_input.GetTensorMutableData<int64_t>();

    for (int32_t i = 0; i != batch_size; ++i) {
      const auto &r = results[i];
      const int64_t *begin = r.tokens.data() + r.tokens.size() - context_size;
      const int64_t *end = r.tokens.data() + r.tokens.size();
      std::copy(begin, end, p);
      p += context_size;
    }

    return decoder_input;
  }

  Ort::Value BuildDecoderInput(const std::vector<Hypothesis> &results,
                               int32_t end_index) {
    assert(end_index <= results.size());

    int32_t batch_size = end_index;
    int32_t context_size = ContextSize();
    std::array<int64_t, 2> shape{batch_size, context_size};

    Ort::Value decoder_input = Ort::Value::CreateTensor<int64_t>(
        Allocator(), shape.data(), shape.size());
    int64_t *p = decoder_input.GetTensorMutableData<int64_t>();

    for (int32_t i = 0; i != batch_size; ++i) {
      const auto &r = results[i];
      const int64_t *begin = r.ys.data() + r.ys.size() - context_size;
      const int64_t *end = r.ys.data() + r.ys.size();
      std::copy(begin, end, p);
      p += context_size;
    }

    return decoder_input;
  }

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

    encoder_input_length_type_ = encoder_sess_->GetInputTypeInfo(1)
                                     .GetTensorTypeAndShapeInfo()
                                     .GetElementType();
    ValidateIntTensorType(encoder_input_length_type_,
        "offline transducer encoder input 1");

    ValidateIntTensorType(
        encoder_sess_->GetOutputTypeInfo(1)
            .GetTensorTypeAndShapeInfo()
            .GetElementType(),
        "offline transducer encoder output 1");

    // get meta data
    Ort::ModelMetadata meta_data = encoder_sess_->GetModelMetadata();
    Ort::AllocatorWithDefaultOptions allocator;
    is_tiny_asr_ = LookupCustomModelMetaData(meta_data, "model_type",
                                             allocator) == "tiny_asr";
    if (config_.debug) {
      std::ostringstream os;
      os << "---encoder---\n";
      PrintModelMetadata(os, meta_data);
#if __OHOS__
      SHERPA_ONNX_LOGE("%{public}s\n", os.str().c_str());
#else
      SHERPA_ONNX_LOGE("%s\n", os.str().c_str());
#endif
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

    GetOutputNames(decoder_sess_.get(), &decoder_output_names_,
                   &decoder_output_names_ptr_);

    decoder_input_type_ = decoder_sess_->GetInputTypeInfo(0)
                              .GetTensorTypeAndShapeInfo()
                              .GetElementType();
    ValidateIntTensorType(decoder_input_type_,
                          "offline transducer decoder input 0");

    // get meta data
    Ort::ModelMetadata meta_data = decoder_sess_->GetModelMetadata();
    if (config_.debug) {
      std::ostringstream os;
      os << "---decoder---\n";
      PrintModelMetadata(os, meta_data);
      SHERPA_ONNX_LOGE("%s\n", os.str().c_str());
    }

    Ort::AllocatorWithDefaultOptions allocator;  // used in the macro below
    SHERPA_ONNX_READ_META_DATA(vocab_size_, "vocab_size");
    SHERPA_ONNX_READ_META_DATA(context_size_, "context_size");
    if (vocab_size_ <= 0 || context_size_ <= 0) {
      throw std::invalid_argument(
          "Expected positive vocab_size and context_size");
    }

    if (is_tiny_asr_) {
      const auto inputs = decoder_input_names_.size();
      const auto history = decoder_sess_->GetInputTypeInfo(0)
                               .GetTensorTypeAndShapeInfo()
                               .GetShape();
      if ((inputs != 1 && inputs != 2) ||
          decoder_output_names_.size() != inputs || history.size() != 2 ||
          history[1] != context_size_) {
        throw std::invalid_argument(
            "Invalid TinyASR decoder history or state count");
      }

      if (inputs == 2) {
        auto input = decoder_sess_->GetInputTypeInfo(1);
        auto output = decoder_sess_->GetOutputTypeInfo(1);
        auto in = input.GetTensorTypeAndShapeInfo();
        auto out = output.GetTensorTypeAndShapeInfo();
        const auto shape = in.GetShape();
        if (in.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            out.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            shape.size() != 3 || shape[1] != 2 || shape[2] <= 0 ||
            shape[2] > INT32_MAX || out.GetShape() != shape) {
          throw std::invalid_argument(
              "Expected TinyASR float decoder state [N, 2, hidden_size]");
        }
        hidden_size_ = shape[2];
      }
    }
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

    // get meta data
    Ort::ModelMetadata meta_data = joiner_sess_->GetModelMetadata();
    if (config_.debug) {
      std::ostringstream os;
      os << "---joiner---\n";
      PrintModelMetadata(os, meta_data);
      SHERPA_ONNX_LOGE("%s\n", os.str().c_str());
    }

    Ort::AllocatorWithDefaultOptions allocator;
    SHERPA_ONNX_READ_META_DATA_WITH_DEFAULT(num_durations_, "num_durations", 0);
    if (num_durations_ == 1) {
      throw std::invalid_argument("A TDT blank needs a positive duration");
    }

    // TinyASR appends duration logits to the token logits. Check the width
    // when it is known at load time, as in #3983.
    auto shape = joiner_sess_->GetOutputTypeInfo(0)
                     .GetTensorTypeAndShapeInfo()
                     .GetShape();
    const int64_t expected = static_cast<int64_t>(vocab_size_) + num_durations_;
    if (shape.empty() || (shape.back() != -1 && shape.back() != expected)) {
      throw std::invalid_argument(
          "Expected joiner output width vocab_size + num_durations = " +
          std::to_string(expected));
    }
  }

 private:
  OfflineModelConfig config_;
  Ort::Env env_;
  Ort::SessionOptions sess_opts_;
  Ort::AllocatorWithDefaultOptions allocator_;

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

  ONNXTensorElementDataType encoder_input_length_type_ =
      ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
  ONNXTensorElementDataType decoder_input_type_ =
      ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;

  bool is_tiny_asr_ = false;
  int64_t hidden_size_ = 0;
  int32_t num_durations_ = 0;
  int32_t vocab_size_ = 0;    // initialized in InitDecoder
  int32_t context_size_ = 0;  // initialized in InitDecoder
};

OfflineTransducerModel::OfflineTransducerModel(const OfflineModelConfig &config)
    : impl_(std::make_unique<Impl>(config)) {}

template <typename Manager>
OfflineTransducerModel::OfflineTransducerModel(Manager *mgr,
                                               const OfflineModelConfig &config)
    : impl_(std::make_unique<Impl>(mgr, config)) {}

OfflineTransducerModel::~OfflineTransducerModel() = default;

std::pair<Ort::Value, Ort::Value> OfflineTransducerModel::RunEncoder(
    Ort::Value features, Ort::Value features_length) {
  return impl_->RunEncoder(std::move(features), std::move(features_length));
}

Ort::Value OfflineTransducerModel::RunDecoder(Ort::Value decoder_input,
                                              Ort::Value *state /*= nullptr*/) {
  return impl_->RunDecoder(std::move(decoder_input), state);
}

Ort::Value OfflineTransducerModel::RunJoiner(Ort::Value encoder_out,
                                             Ort::Value decoder_out) {
  return impl_->RunJoiner(std::move(encoder_out), std::move(decoder_out));
}

int32_t OfflineTransducerModel::VocabSize() const { return impl_->VocabSize(); }

bool OfflineTransducerModel::RequiresGreedySearch() const {
  return impl_->RequiresGreedySearch();
}

bool OfflineTransducerModel::SupportBatchProcessing() const {
  return impl_->SupportBatchProcessing();
}

int32_t OfflineTransducerModel::NumDurations() const {
  return impl_->NumDurations();
}

int32_t OfflineTransducerModel::ContextSize() const {
  return impl_->ContextSize();
}

int32_t OfflineTransducerModel::SubsamplingFactor() const {
  return impl_->SubsamplingFactor();
}

OrtAllocator *OfflineTransducerModel::Allocator() const {
  return impl_->Allocator();
}

Ort::Value OfflineTransducerModel::BuildDecoderInput(
    const std::vector<OfflineTransducerDecoderResult> &results,
    int32_t end_index) const {
  return impl_->BuildDecoderInput(results, end_index);
}

Ort::Value OfflineTransducerModel::BuildDecoderInput(
    const std::vector<Hypothesis> &results, int32_t end_index) const {
  return impl_->BuildDecoderInput(results, end_index);
}

#if __ANDROID_API__ >= 9
template OfflineTransducerModel::OfflineTransducerModel(
    AAssetManager *mgr, const OfflineModelConfig &config);
#endif

#if __OHOS__
template OfflineTransducerModel::OfflineTransducerModel(
    NativeResourceManager *mgr, const OfflineModelConfig &config);
#endif

}  // namespace sherpa_onnx
