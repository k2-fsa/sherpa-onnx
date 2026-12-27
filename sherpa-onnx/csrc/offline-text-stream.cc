// sherpa-onnx/csrc/offline-text-stream.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-text-stream.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>

#include "nlohmann/json.hpp"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

std::string OfflineTranslationResult::AsJsonString() const {
  nlohmann::json value;
  value["text"] = text;
  value["source_language"] = source_language;
  value["target_language"] = target_language;
  value["input_tokens"] = input_tokens;
  value["generated_tokens"] = generated_tokens;
  value["complete"] = complete;
  value["cancelled"] = cancelled;
  value["error"] = error;

  value["chunks"] = nlohmann::json::array();
  for (const auto &chunk : chunks) {
    nlohmann::json item;
    item["source_begin"] = chunk.source_begin;
    item["source_end"] = chunk.source_end;
    item["text"] = chunk.text;
    item["token_ids"] = chunk.token_ids;
    item["input_tokens"] = chunk.input_tokens;
    item["generated_tokens"] = chunk.generated_tokens;
    item["finish_reason"] = chunk.finish_reason;
    value["chunks"].push_back(std::move(item));
  }

  return value.dump(2);
}

class OfflineTextStream::Impl {
 public:
  std::string source_text_;
  std::unordered_map<std::string, std::string> options_;
  OfflineTranslationResult result_;
};

OfflineTextStream::OfflineTextStream() : impl_(std::make_unique<Impl>()) {}
OfflineTextStream::~OfflineTextStream() = default;

void OfflineTextStream::SetSourceText(std::string text) {
  impl_->source_text_ = std::move(text);
  impl_->result_ = {};
}

const std::string &OfflineTextStream::GetSourceText() const {
  return impl_->source_text_;
}

void OfflineTextStream::SetOption(const std::string &key,
                                  const std::string &value) {
  impl_->options_[key] = value;
}

bool OfflineTextStream::HasOption(const std::string &key) const {
  return impl_->options_.count(key) != 0;
}

const std::string &OfflineTextStream::GetOption(const std::string &key) const {
  auto it = impl_->options_.find(key);
  if (it != impl_->options_.end()) {
    return it->second;
  }

  static const std::string empty;
  return empty;
}

int32_t OfflineTextStream::GetOptionInt(const std::string &key,
                                        int32_t default_value /*= 0*/) const {
  if (HasOption(key)) {
    return ToIntOrDefault(GetOption(key), default_value);
  }

  return default_value;
}

float OfflineTextStream::GetOptionFloat(const std::string &key,
                                        float default_value /*= 0*/) const {
  if (HasOption(key)) {
    return ToFloatOrDefault(GetOption(key), default_value);
  }

  return default_value;
}

void OfflineTextStream::SetResult(OfflineTranslationResult result) {
  impl_->result_ = std::move(result);
}

const OfflineTranslationResult &OfflineTextStream::GetResult() const {
  return impl_->result_;
}

}  // namespace sherpa_onnx
