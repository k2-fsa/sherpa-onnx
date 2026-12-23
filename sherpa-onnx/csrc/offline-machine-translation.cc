// sherpa-onnx/csrc/offline-machine-translation.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-machine-translation.h"

#include <memory>
#include <sstream>
#include <string>
#include <utility>

#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/offline-machine-translation-impl.h"

#if __ANDROID_API__ >= 9
#include "android/asset_manager.h"
#endif

#if __OHOS__
#include "rawfile/raw_file_manager.h"
#endif

namespace sherpa_onnx {

void OfflineMachineTranslationConfig::Register(ParseOptions *po) {
  model_config.Register(po);

  po->Register("source-language", &source_language,
               "Source language tag or ISO 639-1 alias (required)");

  po->Register("target-language", &target_language,
               "Target language tag or ISO 639-1 alias (required)");

  po->Register("max-source-tokens", &max_source_tokens,
               "Maximum encoder tokens per chunk, including prompt tokens");

  po->Register("max-new-tokens", &max_new_tokens,
               "Maximum generated tokens per chunk");

  po->Register("split-text", &split_text,
               "Split long source text into bounded chunks");
}

// Share request validation while selecting filesystem or resource-manager
// model validation through the supplied lambda.
template <typename ValidateModel>
static bool ValidateOfflineMachineTranslationConfig(
    const OfflineMachineTranslationConfig &config,
    const ValidateModel &validate_model) {
  if (!validate_model(config.model_config)) {
    return false;
  }

  if (config.max_source_tokens < 5 || config.max_new_tokens < 1) {
    SHERPA_ONNX_LOGE(
        "Token limits must be positive and max-source-tokens >= 5");
    return false;
  }

  return true;
}

bool OfflineMachineTranslationConfig::Validate() const {
  return ValidateOfflineMachineTranslationConfig(
      *this, [](const auto &model) -> bool { return model.Validate(); });
}

template <typename Manager>
bool OfflineMachineTranslationConfig::Validate(Manager *mgr) const {
  return ValidateOfflineMachineTranslationConfig(
      *this, [mgr](const auto &model) -> bool { return model.Validate(mgr); });
}

#if __ANDROID_API__ >= 9
template bool OfflineMachineTranslationConfig::Validate(
    AAssetManager *mgr) const;
#endif

#if __OHOS__
template bool OfflineMachineTranslationConfig::Validate(
    NativeResourceManager *mgr) const;
#endif

std::string OfflineMachineTranslationConfig::ToString() const {
  std::ostringstream os;

  os << "OfflineMachineTranslationConfig(";
  os << "model_config=" << model_config.ToString() << ", ";
  os << "source_language=\"" << source_language << "\", ";
  os << "target_language=\"" << target_language << "\", ";
  os << "max_source_tokens=" << max_source_tokens << ", ";
  os << "max_new_tokens=" << max_new_tokens << ", ";
  os << "split_text=" << (split_text ? "True" : "False") << ")";

  return os.str();
}

OfflineMachineTranslation::OfflineMachineTranslation(
    const OfflineMachineTranslationConfig &config)
    : impl_(OfflineMachineTranslationImpl::Create(config)) {}

template <typename Manager>
OfflineMachineTranslation::OfflineMachineTranslation(
    Manager *mgr, const OfflineMachineTranslationConfig &config)
    : impl_(OfflineMachineTranslationImpl::Create(mgr, config)) {}

OfflineMachineTranslation::~OfflineMachineTranslation() = default;

std::unique_ptr<OfflineTextStream> OfflineMachineTranslation::CreateStream()
    const {
  return impl_->CreateStream();
}

void OfflineMachineTranslation::TranslateStream(
    OfflineTextStream *stream,
    OfflineTranslationCallback callback /*= nullptr*/,
    void *user_data /*= nullptr*/) const {
  impl_->TranslateStream(stream, std::move(callback), user_data);
}

#if __ANDROID_API__ >= 9
template OfflineMachineTranslation::OfflineMachineTranslation(
    AAssetManager *mgr, const OfflineMachineTranslationConfig &config);
#endif

#if __OHOS__
template OfflineMachineTranslation::OfflineMachineTranslation(
    NativeResourceManager *mgr, const OfflineMachineTranslationConfig &config);
#endif

}  // namespace sherpa_onnx
