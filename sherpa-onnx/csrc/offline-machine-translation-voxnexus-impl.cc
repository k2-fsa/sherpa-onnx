// sherpa-onnx/csrc/offline-machine-translation-voxnexus-impl.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-machine-translation-voxnexus-impl.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "Eigen/Dense"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/offline-text-chunk.h"
#include "sherpa-onnx/csrc/onnx-utils.h"
#include "sherpa-onnx/csrc/text-utils.h"

#if __ANDROID_API__ >= 9
#include "android/asset_manager.h"
#endif

#if __OHOS__
#include "rawfile/raw_file_manager.h"
#endif

namespace sherpa_onnx {
namespace {

Ort::Value MakeInt64Tensor(OrtAllocator *allocator,
                           const std::vector<int64_t> &values,
                           const std::vector<int64_t> &shape) {
  auto tensor =
      Ort::Value::CreateTensor<int64_t>(allocator, shape.data(), shape.size());
  std::copy(values.begin(), values.end(),
            tensor.GetTensorMutableData<int64_t>());
  return tensor;
}

// VoxNexus uses FLORES/NLLB-style language-script tags internally. Accept
// familiar ISO 639-1 aliases at the API boundary and keep canonical tags
// unchanged so that additional model-specific tags can still be passed.
std::string ResolveLanguageAlias(const std::string &language) {
  static const std::unordered_map<std::string, std::string> aliases = {
      {"ar", "arb_Arab"},      {"bn", "ben_Beng"},    {"cs", "ces_Latn"},
      {"de", "deu_Latn"},      {"en", "eng_Latn"},    {"es", "spa_Latn"},
      {"fa", "pes_Arab"},      {"fr", "fra_Latn"},    {"gu", "guj_Gujr"},
      {"he", "heb_Hebr"},      {"hi", "hin_Deva"},    {"id", "ind_Latn"},
      {"it", "ita_Latn"},      {"ja", "jpn_Jpan"},    {"km", "khm_Khmr"},
      {"ko", "kor_Hang"},      {"mr", "mar_Deva"},    {"ms", "zsm_Latn"},
      {"my", "mya_Mymr"},      {"nl", "nld_Latn"},    {"pl", "pol_Latn"},
      {"pt", "por_Latn"},      {"ru", "rus_Cyrl"},    {"ta", "tam_Taml"},
      {"te", "tel_Telu"},      {"th", "tha_Thai"},    {"tl", "tgl_Latn"},
      {"tr", "tur_Latn"},      {"uk", "ukr_Cyrl"},    {"ur", "urd_Arab"},
      {"vi", "vie_Latn"},      {"zh", "zho_Hans"},    {"zh-CN", "zho_Hans"},
      {"zh-Hans", "zho_Hans"}, {"zh-TW", "zho_Hant"}, {"zh-Hant", "zho_Hant"},
  };

  auto it = aliases.find(language);
  return it == aliases.end() ? language : it->second;
}

}  // namespace

OfflineMachineTranslationVoxNexusImpl::OfflineMachineTranslationVoxNexusImpl(
    const OfflineMachineTranslationConfig &config)
    : config_(config),
      model_(std::make_unique<OfflineMachineTranslationVoxNexusModel>(
          config.model_config)),
      tokenizer_(std::make_unique<T5Gemma2Tokenizer>(
          config.model_config.voxnexus.tokenizer)) {
  ValidateConfig();
}

template <typename Manager>
OfflineMachineTranslationVoxNexusImpl::OfflineMachineTranslationVoxNexusImpl(
    Manager *mgr, const OfflineMachineTranslationConfig &config)
    : config_(config),
      model_(std::make_unique<OfflineMachineTranslationVoxNexusModel>(
          mgr, config.model_config)),
      tokenizer_(std::make_unique<T5Gemma2Tokenizer>(
          mgr, config.model_config.voxnexus.tokenizer)) {
  ValidateConfig();
}

void OfflineMachineTranslationVoxNexusImpl::ValidateConfig() const {
  const auto &metadata = model_->GetModelMetaData();
  if (config_.max_new_tokens > metadata.cache_capacity) {
    throw std::invalid_argument("max_new_tokens (" +
                                std::to_string(config_.max_new_tokens) +
                                ") exceeds decoder cache capacity (" +
                                std::to_string(metadata.cache_capacity) + ")");
  }
}

OfflineMachineTranslationVoxNexusImpl::
    ~OfflineMachineTranslationVoxNexusImpl() = default;

std::unique_ptr<OfflineTextStream>
OfflineMachineTranslationVoxNexusImpl::CreateStream() const {
  return std::make_unique<OfflineTextStream>();
}

std::vector<int64_t> OfflineMachineTranslationVoxNexusImpl::BuildSourceIds(
    std::string_view text, const std::string &source_language,
    const std::string &target_language) const {
  int64_t source_id = tokenizer_->GetTokenId("<src=" + source_language + ">");
  int64_t target_id = tokenizer_->GetTokenId("<tgt=" + target_language + ">");

  if (source_id < 0 || target_id < 0) {
    return {};
  }

  std::vector<int64_t> ids;
  ids.reserve(text.size() + 4);
  ids.push_back(tokenizer_->GetBosTokenId());
  ids.push_back(source_id);
  ids.push_back(target_id);
  auto text_ids = tokenizer_->Encode(text);
  ids.insert(ids.end(), text_ids.begin(), text_ids.end());
  ids.push_back(tokenizer_->GetEosTokenId());

  return ids;
}

bool OfflineMachineTranslationVoxNexusImpl::SelectGreedyToken(
    const Ort::Value &logits, int64_t *token_id, std::string *error) const {
  const int32_t vocab_size = model_->GetModelMetaData().vocab_size;
  auto info = logits.GetTensorTypeAndShapeInfo();
  if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
      info.GetShape() != std::vector<int64_t>{1, 1, vocab_size}) {
    *error = "Unexpected decoder logits type or shape";
    return false;
  }

  const float *data = logits.GetTensorData<float>();
  Eigen::Map<const Eigen::VectorXf> values(data, vocab_size);
  if (!values.allFinite()) {
    *error = "Decoder produced non-finite logits";
    return false;
  }

  Eigen::Index best = 0;
  values.maxCoeff(&best);
  *token_id = static_cast<int64_t>(best);
  return true;
}

bool OfflineMachineTranslationVoxNexusImpl::DecodeOneToken(
    int64_t token_id, int32_t offset, Ort::Value &cross_k, Ort::Value &cross_v,
    Ort::Value &attention_mask, Ort::Value *self_k, Ort::Value *self_v,
    int64_t *next_token, std::string *error) const {
  auto token = MakeInt64Tensor(model_->Allocator(), {token_id}, {1, 1});
  auto offset_tensor = MakeInt64Tensor(model_->Allocator(), {offset}, {1});
  auto decoder = model_->ForwardDecoder(
      std::move(token), std::move(*self_k), std::move(*self_v), View(&cross_k),
      View(&cross_v), View(&attention_mask), std::move(offset_tensor));

  auto logits = std::move(std::get<0>(decoder));
  *self_k = std::move(std::get<1>(decoder));
  *self_v = std::move(std::get<2>(decoder));

  return SelectGreedyToken(logits, next_token, error);
}

bool OfflineMachineTranslationVoxNexusImpl::TranslateChunk(
    const std::vector<int64_t> &source_ids, int32_t max_new_tokens,
    OfflineTranslationChunkResult *result, std::string *error) const {
  result->input_tokens = static_cast<int64_t>(source_ids.size());

  std::vector<int64_t> shape{1, static_cast<int64_t>(source_ids.size())};
  std::vector<int64_t> mask(source_ids.size(), 1);
  auto tokens = MakeInt64Tensor(model_->Allocator(), source_ids, shape);
  auto attention_mask = MakeInt64Tensor(model_->Allocator(), mask, shape);
  auto cross = model_->ForwardEncoder(std::move(tokens), View(&attention_mask));
  auto caches = model_->GetInitialSelfKVCache();
  Ort::Value self_k = std::move(caches.first);
  Ort::Value self_v = std::move(caches.second);

  int64_t token_id = model_->GetModelMetaData().decoder_start_token_id;
  for (int32_t offset = 0; offset < max_new_tokens; ++offset) {
    int64_t next_token = 0;
    if (!DecodeOneToken(token_id, offset, cross.first, cross.second,
                        attention_mask, &self_k, &self_v, &next_token, error)) {
      return false;
    }

    result->token_ids.push_back(next_token);
    ++result->generated_tokens;
    if (next_token == model_->GetModelMetaData().eos_token_id) {
      result->finish_reason = "eos";
      break;
    }

    token_id = next_token;
  }

  if (result->finish_reason.empty()) {
    result->finish_reason = "max_new_tokens";
  }

  result->text = tokenizer_->Decode(result->token_ids, true);
  return true;
}

OfflineMachineTranslationVoxNexusOptions
OfflineMachineTranslationVoxNexusOptions::GetOptions(
    const OfflineMachineTranslationConfig &config,
    const OfflineTextStream &stream) {
  OfflineMachineTranslationVoxNexusOptions options;
  options.source_language = ResolveLanguageAlias(
      stream.HasOption("source_language") ? stream.GetOption("source_language")
                                          : config.source_language);
  options.target_language = ResolveLanguageAlias(
      stream.HasOption("target_language") ? stream.GetOption("target_language")
                                          : config.target_language);

  options.max_source_tokens =
      stream.GetOptionInt("max_source_tokens", config.max_source_tokens);
  options.max_new_tokens =
      stream.GetOptionInt("max_new_tokens", config.max_new_tokens);
  options.split_text =
      stream.GetOptionInt("split_text", config.split_text) != 0;

  return options;
}

bool OfflineMachineTranslationVoxNexusImpl::ValidateRequest(
    const OfflineTextStream &stream,
    const OfflineMachineTranslationVoxNexusOptions &options,
    OfflineTranslationResult *result) const {
  if (options.source_language.empty() || options.target_language.empty()) {
    result->error = "source_language and target_language must be specified";
    return false;
  }

  const auto &metadata = model_->GetModelMetaData();
  if (options.max_source_tokens < 5 || options.max_new_tokens < 1 ||
      options.max_new_tokens > metadata.cache_capacity) {
    result->error = "Invalid token limits: max_source_tokens=" +
                    std::to_string(options.max_source_tokens) +
                    " (expected >= 5), max_new_tokens=" +
                    std::to_string(options.max_new_tokens) + " (expected 1.." +
                    std::to_string(metadata.cache_capacity) + ")";
    return false;
  }

  const std::string &source_text = stream.GetSourceText();
  if (!IsUtf8(source_text)) {
    result->error = "Source text is not valid UTF-8";
    return false;
  }

  const bool source_language_supported =
      tokenizer_->GetTokenId("<src=" + options.source_language + ">") >= 0;
  const bool target_language_supported =
      tokenizer_->GetTokenId("<tgt=" + options.target_language + ">") >= 0;
  if (!source_language_supported || !target_language_supported) {
    if (!source_language_supported && !target_language_supported) {
      result->error = "Unsupported source language '" +
                      options.source_language + "' and target language '" +
                      options.target_language + "'";
    } else if (!source_language_supported) {
      result->error =
          "Unsupported source language '" + options.source_language + "'";
    } else {
      result->error =
          "Unsupported target language '" + options.target_language + "'";
    }

    return false;
  }

  return true;
}

void OfflineMachineTranslationVoxNexusImpl::TranslateChunks(
    const std::string &source_text,
    const OfflineMachineTranslationVoxNexusOptions &options,
    OfflineTranslationCallback callback, void *user_data,
    OfflineTranslationResult *result) const {
  if (source_text.empty()) {
    SHERPA_ONNX_LOGE("Warning: source text is empty; nothing to translate");
    result->complete = true;
    return;
  }

  auto fits = [&](std::string_view piece) {
    return BuildSourceIds(piece, options.source_language,
                          options.target_language)
               .size() <= static_cast<size_t>(options.max_source_tokens);
  };

  if (!options.split_text && !fits(source_text)) {
    result->error = "Input exceeds max_source_tokens and split_text is false";
    return;
  }

  size_t begin = 0;
  // A candidate holds at most four UTF-8 bytes per payload token. The exact
  // tokenizer count below is authoritative; this cap bounds preprocessing.
  const size_t source_size = source_text.size();
  const size_t payload_tokens =
      static_cast<size_t>(options.max_source_tokens - 4);
  const size_t candidate_bytes =
      payload_tokens > source_size / 4 ? source_size : payload_tokens * 4;

  while (begin < source_text.size()) {
    auto range = FindNextOfflineTextChunk(
        source_text, begin,
        options.split_text ? candidate_bytes : source_text.size(), fits);
    if (range.end == begin) {
      result->error = "Source token limit is too small for a single character";
      break;
    }

    auto piece = std::string_view(source_text).substr(begin, range.end - begin);
    auto source_ids =
        BuildSourceIds(piece, options.source_language, options.target_language);
    OfflineTranslationChunkResult chunk;
    std::string chunk_error;
    try {
      if (!TranslateChunk(source_ids, options.max_new_tokens, &chunk,
                          &chunk_error)) {
        result->error = std::move(chunk_error);
        break;
      }
    } catch (const std::exception &e) {
      result->error = std::string("Translation failed: ") + e.what();
      break;
    }

    chunk.source_begin = static_cast<int64_t>(begin);
    chunk.source_end = static_cast<int64_t>(range.end);
    result->input_tokens += chunk.input_tokens;
    result->generated_tokens += chunk.generated_tokens;

    if (!result->text.empty() && result->text.back() != '\n' &&
        !chunk.text.empty() &&
        options.target_language.find("_Hans") == std::string::npos &&
        options.target_language.find("_Hant") == std::string::npos &&
        options.target_language.find("_Jpan") == std::string::npos &&
        options.target_language.find("_Khmr") == std::string::npos &&
        options.target_language.find("_Thai") == std::string::npos) {
      result->text.push_back(' ');
    }

    result->text += chunk.text;
    if (range.paragraph_end && !result->text.empty()) {
      result->text.push_back('\n');
    }

    bool output_limited = chunk.finish_reason == "max_new_tokens";
    result->chunks.push_back(std::move(chunk));
    float progress =
        static_cast<float>(range.end) / static_cast<float>(source_text.size());

    if (callback) {
      try {
        if (callback(result->chunks.back(), progress, user_data) == 0 &&
            range.end < source_text.size()) {
          result->cancelled = true;
          break;
        }
      } catch (const std::exception &e) {
        result->error = std::string("Translation callback failed: ") + e.what();
        result->cancelled = true;
        break;
      } catch (...) {
        result->error = "Translation callback failed";
        result->cancelled = true;
        break;
      }
    }

    begin = range.end;

    if (output_limited) {
      break;
    }
  }

  result->complete = !result->cancelled && result->error.empty() &&
                     begin == source_text.size();
  if (result->complete) {
    for (const auto &chunk : result->chunks) {
      if (chunk.finish_reason != "eos") {
        result->complete = false;
        break;
      }
    }
  }
}

OfflineTranslationResult OfflineMachineTranslationVoxNexusImpl::Translate(
    const OfflineTextStream &stream, const OfflineTranslationCallback &callback,
    void *user_data) const {
  OfflineTranslationResult result;
  auto options =
      OfflineMachineTranslationVoxNexusOptions::GetOptions(config_, stream);

  result.source_language = options.source_language;
  result.target_language = options.target_language;
  if (!ValidateRequest(stream, options, &result)) {
    return result;
  }

  const std::string &source_text = stream.GetSourceText();
  TranslateChunks(source_text, options, callback, user_data, &result);
  return result;
}

void OfflineMachineTranslationVoxNexusImpl::TranslateStream(
    OfflineTextStream *stream, OfflineTranslationCallback callback,
    void *user_data) const {
  if (stream == nullptr) {
    return;
  }

  OfflineTranslationResult result;
  try {
    result = Translate(*stream, callback, user_data);
  } catch (const std::exception &e) {
    result.error = std::string("Translation failed: ") + e.what();
  } catch (...) {
    result.error = "Translation failed";
  }

  stream->SetResult(std::move(result));
}

#if __ANDROID_API__ >= 9
template OfflineMachineTranslationVoxNexusImpl::
    OfflineMachineTranslationVoxNexusImpl(
        AAssetManager *mgr, const OfflineMachineTranslationConfig &config);
#endif

#if __OHOS__
template OfflineMachineTranslationVoxNexusImpl::
    OfflineMachineTranslationVoxNexusImpl(
        NativeResourceManager *mgr,
        const OfflineMachineTranslationConfig &config);
#endif

}  // namespace sherpa_onnx
