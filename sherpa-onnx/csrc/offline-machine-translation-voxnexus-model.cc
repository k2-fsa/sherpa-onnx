// sherpa-onnx/csrc/offline-machine-translation-voxnexus-model.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-machine-translation-voxnexus-model.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/onnx-utils.h"
#include "sherpa-onnx/csrc/session.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

class OfflineMachineTranslationVoxNexusModel::Impl {
 public:
  explicit Impl(const OfflineMachineTranslationModelConfig &config)
      : env_(ORT_LOGGING_LEVEL_ERROR),
        session_options_(GetSessionOptions(config)),
        allocator_{} {
    encoder_ = std::make_unique<Ort::Session>(
        env_, SHERPA_ONNX_TO_ORT_PATH(config.voxnexus.encoder),
        session_options_);
    decoder_ = std::make_unique<Ort::Session>(
        env_, SHERPA_ONNX_TO_ORT_PATH(config.voxnexus.decoder),
        session_options_);

    Init(config.debug);
  }

  template <typename Manager>
  Impl(Manager *mgr, const OfflineMachineTranslationModelConfig &config)
      : env_(ORT_LOGGING_LEVEL_ERROR),
        session_options_(GetSessionOptions(config)),
        allocator_{} {
    auto encoder = ReadFile(mgr, config.voxnexus.encoder);
    encoder_ = std::make_unique<Ort::Session>(env_, encoder.data(),
                                              encoder.size(), session_options_);

    auto decoder = ReadFile(mgr, config.voxnexus.decoder);
    decoder_ = std::make_unique<Ort::Session>(env_, decoder.data(),
                                              decoder.size(), session_options_);

    Init(config.debug);
  }

  std::pair<Ort::Value, Ort::Value> ForwardEncoder(
      Ort::Value tokens, Ort::Value attention_mask) const {
    std::array<Ort::Value, 2> inputs = {std::move(tokens),
                                        std::move(attention_mask)};

    auto outputs = encoder_->Run(
        {}, encoder_input_names_ptr_.data(), inputs.data(), inputs.size(),
        encoder_output_names_ptr_.data(), encoder_output_names_ptr_.size());

    return {std::move(outputs[0]), std::move(outputs[1])};
  }

  std::tuple<Ort::Value, Ort::Value, Ort::Value> ForwardDecoder(
      Ort::Value tokens, Ort::Value self_k, Ort::Value self_v,
      Ort::Value cross_k, Ort::Value cross_v, Ort::Value attention_mask,
      Ort::Value offset) const {
    std::array<Ort::Value, 7> inputs = {
        std::move(tokens),  std::move(self_k),  std::move(self_v),
        std::move(cross_k), std::move(cross_v), std::move(attention_mask),
        std::move(offset)};

    auto outputs = decoder_->Run(
        {}, decoder_input_names_ptr_.data(), inputs.data(), inputs.size(),
        decoder_output_names_ptr_.data(), decoder_output_names_ptr_.size());

    return {std::move(outputs[0]), std::move(outputs[1]),
            std::move(outputs[2])};
  }

  std::pair<Ort::Value, Ort::Value> GetInitialSelfKVCache(int32_t batch_size) {
    std::array<int64_t, 5> shape{meta_data_.num_decoder_layers, batch_size,
                                 meta_data_.num_key_value_heads,
                                 meta_data_.cache_capacity,
                                 meta_data_.head_dim};
    auto k =
        Ort::Value::CreateTensor<float>(allocator_, shape.data(), shape.size());
    auto v =
        Ort::Value::CreateTensor<float>(allocator_, shape.data(), shape.size());

    size_t count = static_cast<size_t>(shape[0]) * shape[1] * shape[2] *
                   shape[3] * shape[4];
    std::fill_n(k.GetTensorMutableData<float>(), count, 0.0f);
    std::fill_n(v.GetTensorMutableData<float>(), count, 0.0f);

    return {std::move(k), std::move(v)};
  }

  const OfflineMachineTranslationVoxNexusModelMetaData &GetModelMetaData()
      const {
    return meta_data_;
  }

  OrtAllocator *Allocator() { return allocator_; }

 private:
  // Initialize the shared graph interface after either loading path.
  void Init(bool debug) {
    GetInputNames(encoder_.get(), &encoder_input_names_,
                  &encoder_input_names_ptr_);
    GetOutputNames(encoder_.get(), &encoder_output_names_,
                   &encoder_output_names_ptr_);
    GetInputNames(decoder_.get(), &decoder_input_names_,
                  &decoder_input_names_ptr_);
    GetOutputNames(decoder_.get(), &decoder_output_names_,
                   &decoder_output_names_ptr_);

    InitMetaData();
    ValidateGraphNames();

    if (debug) {
      std::ostringstream os;
      os << "--- VoxNexus encoder ---\n";
      PrintModelMetadata(os, encoder_->GetModelMetadata());
      os << "--- VoxNexus decoder ---\n";
      PrintModelMetadata(os, decoder_->GetModelMetadata());
      os << "Encoder inputs: ";
      for (const auto &name : encoder_input_names_) {
        os << name << " ";
      }
      os << "\nEncoder outputs: ";
      for (const auto &name : encoder_output_names_) {
        os << name << " ";
      }
      os << "\nDecoder inputs: ";
      for (const auto &name : decoder_input_names_) {
        os << name << " ";
      }
      os << "\nDecoder outputs: ";
      for (const auto &name : decoder_output_names_) {
        os << name << " ";
      }
      SHERPA_ONNX_LOGE("%s", os.str().c_str());
    }
  }

  void InitMetaData() {
    auto metadata = decoder_->GetModelMetadata();
    std::string model_type =
        LookupCustomModelMetaData(metadata, "model_type", allocator_);
    if (model_type != "voxnexus-mt") {
      SHERPA_ONNX_LOGE("Expected model_type=voxnexus-mt, got: '%s'",
                       model_type.c_str());
      SHERPA_ONNX_EXIT(-1);
    }

    meta_data_.num_decoder_layers = ReadInt(metadata, "num_decoder_layers");
    meta_data_.num_key_value_heads = ReadInt(metadata, "num_key_value_heads");
    meta_data_.head_dim = ReadInt(metadata, "head_dim");
    meta_data_.cache_capacity = ReadInt(metadata, "cache_capacity");
    meta_data_.vocab_size = ReadInt(metadata, "vocab_size");
    meta_data_.bos_token_id = ReadInt64(metadata, "bos_token_id");
    meta_data_.eos_token_id = ReadInt64(metadata, "eos_token_id");
    meta_data_.decoder_start_token_id =
        ReadInt64(metadata, "decoder_start_token_id");

    if (meta_data_.num_decoder_layers < 1 ||
        meta_data_.num_key_value_heads < 1 || meta_data_.head_dim < 1 ||
        meta_data_.cache_capacity < 1 || meta_data_.vocab_size < 1) {
      SHERPA_ONNX_LOGE("Invalid VoxNexus ONNX metadata");
      SHERPA_ONNX_EXIT(-1);
    }

    if (meta_data_.bos_token_id < 0 ||
        meta_data_.bos_token_id >= meta_data_.vocab_size ||
        meta_data_.eos_token_id < 0 ||
        meta_data_.eos_token_id >= meta_data_.vocab_size ||
        meta_data_.decoder_start_token_id < 0 ||
        meta_data_.decoder_start_token_id >= meta_data_.vocab_size) {
      SHERPA_ONNX_LOGE("Invalid token IDs in VoxNexus ONNX metadata");
      SHERPA_ONNX_EXIT(-1);
    }
  }

  int32_t ReadInt(const Ort::ModelMetadata &metadata, const std::string &key) {
    auto value = LookupCustomModelMetaData(metadata, key.c_str(), allocator_);
    return ToIntOrDefault(value, -1);
  }

  int64_t ReadInt64(const Ort::ModelMetadata &metadata,
                    const std::string &key) {
    auto value = LookupCustomModelMetaData(metadata, key.c_str(), allocator_);
    int64_t result = -1;
    if (!ConvertStringToInteger(value, &result)) {
      SHERPA_ONNX_LOGE("Invalid or missing ONNX metadata: '%s'", key.c_str());
    }

    return result;
  }

  void ValidateGraphNames() const {
    const std::vector<std::string> expected_encoder_inputs = {"tokens",
                                                              "attention_mask"};
    const std::vector<std::string> expected_encoder_outputs = {
        "n_layer_cross_k", "n_layer_cross_v"};
    const std::vector<std::string> expected_decoder_inputs = {
        "tokens",          "in_n_layer_self_k_cache", "in_n_layer_self_v_cache",
        "n_layer_cross_k", "n_layer_cross_v",         "attention_mask",
        "offset"};
    const std::vector<std::string> expected_decoder_outputs = {
        "logits", "out_n_layer_self_k_cache", "out_n_layer_self_v_cache"};

    if (encoder_input_names_ != expected_encoder_inputs ||
        encoder_output_names_ != expected_encoder_outputs ||
        decoder_input_names_ != expected_decoder_inputs ||
        decoder_output_names_ != expected_decoder_outputs) {
      SHERPA_ONNX_LOGE("Unexpected VoxNexus ONNX graph interface");
      SHERPA_ONNX_EXIT(-1);
    }
  }

  Ort::Env env_;
  Ort::SessionOptions session_options_;
  Ort::AllocatorWithDefaultOptions allocator_;
  std::unique_ptr<Ort::Session> encoder_;
  std::unique_ptr<Ort::Session> decoder_;

  std::vector<std::string> encoder_input_names_;
  std::vector<const char *> encoder_input_names_ptr_;
  std::vector<std::string> encoder_output_names_;
  std::vector<const char *> encoder_output_names_ptr_;
  std::vector<std::string> decoder_input_names_;
  std::vector<const char *> decoder_input_names_ptr_;
  std::vector<std::string> decoder_output_names_;
  std::vector<const char *> decoder_output_names_ptr_;

  OfflineMachineTranslationVoxNexusModelMetaData meta_data_;
};

OfflineMachineTranslationVoxNexusModel::OfflineMachineTranslationVoxNexusModel(
    const OfflineMachineTranslationModelConfig &config)
    : impl_(std::make_unique<Impl>(config)) {}

template <typename Manager>
OfflineMachineTranslationVoxNexusModel::OfflineMachineTranslationVoxNexusModel(
    Manager *mgr, const OfflineMachineTranslationModelConfig &config)
    : impl_(std::make_unique<Impl>(mgr, config)) {}

OfflineMachineTranslationVoxNexusModel::
    ~OfflineMachineTranslationVoxNexusModel() = default;

std::pair<Ort::Value, Ort::Value>
OfflineMachineTranslationVoxNexusModel::ForwardEncoder(
    Ort::Value tokens, Ort::Value attention_mask) const {
  return impl_->ForwardEncoder(std::move(tokens), std::move(attention_mask));
}

std::tuple<Ort::Value, Ort::Value, Ort::Value>
OfflineMachineTranslationVoxNexusModel::ForwardDecoder(
    Ort::Value tokens, Ort::Value self_k, Ort::Value self_v, Ort::Value cross_k,
    Ort::Value cross_v, Ort::Value attention_mask, Ort::Value offset) const {
  return impl_->ForwardDecoder(std::move(tokens), std::move(self_k),
                               std::move(self_v), std::move(cross_k),
                               std::move(cross_v), std::move(attention_mask),
                               std::move(offset));
}

std::pair<Ort::Value, Ort::Value>
OfflineMachineTranslationVoxNexusModel::GetInitialSelfKVCache(
    int32_t batch_size /*= 1*/) const {
  return impl_->GetInitialSelfKVCache(batch_size);
}

const OfflineMachineTranslationVoxNexusModelMetaData &
OfflineMachineTranslationVoxNexusModel::GetModelMetaData() const {
  return impl_->GetModelMetaData();
}

OrtAllocator *OfflineMachineTranslationVoxNexusModel::Allocator() const {
  return impl_->Allocator();
}

#if __ANDROID_API__ >= 9
template OfflineMachineTranslationVoxNexusModel::
    OfflineMachineTranslationVoxNexusModel(
        AAssetManager *mgr, const OfflineMachineTranslationModelConfig &config);
#endif

#if __OHOS__
template OfflineMachineTranslationVoxNexusModel::
    OfflineMachineTranslationVoxNexusModel(
        NativeResourceManager *mgr,
        const OfflineMachineTranslationModelConfig &config);
#endif

}  // namespace sherpa_onnx
