// sherpa-onnx/csrc/t5gemma2-tokenizer.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/t5gemma2-tokenizer.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if __ANDROID_API__ >= 9
#include "android/asset_manager.h"
#endif

#if __OHOS__
#include "rawfile/raw_file_manager.h"
#endif

#include "nlohmann/json.hpp"
#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

namespace {

using json = nlohmann::json;

std::string Key(const std::string &a, const std::string &b) {
  // A length prefix keeps pairs distinct even when a token contains a tab.
  return std::to_string(a.size()) + ":" + a + b;
}

// Return one UTF-8 string for each Unicode code point. SplitUtf8() is not
// suitable here because it groups consecutive Latin characters, while BPE
// starts with individual symbols before applying merge rules.
std::vector<std::string> SplitUtf8Characters(std::string_view text) {
  std::vector<std::string> characters;
  for (char32_t character : Utf8ToUtf32(text)) {
    characters.push_back(Utf32ToUtf8(character));
  }

  return characters;
}

}  // namespace

T5Gemma2Tokenizer::T5Gemma2Tokenizer(const std::string &tokenizer_json) {
  auto data = ReadFile(tokenizer_json);
  Init(std::string(data.begin(), data.end()));
}

template <typename Manager>
T5Gemma2Tokenizer::T5Gemma2Tokenizer(Manager *mgr,
                                     const std::string &tokenizer_json) {
  auto data = ReadFile(mgr, tokenizer_json);
  Init(std::string(data.begin(), data.end()));
}

void T5Gemma2Tokenizer::Init(const std::string &content) {
  json root = json::parse(content);
  const auto &vocab = root.at("model").at("vocab");
  int32_t max_id = -1;

  for (const auto &it : vocab.items()) {
    int32_t id = it.value().get<int32_t>();
    token2id_[it.key()] = id;
    max_id = std::max(max_id, id);
  }

  id2token_.assign(static_cast<size_t>(max_id) + 1, "");
  for (const auto &it : token2id_) {
    id2token_[it.second] = it.first;
  }

  int32_t rank = 0;
  for (const auto &merge : root.at("model").at("merges")) {
    std::string left, right;
    if (merge.is_array()) {
      left = merge[0].get<std::string>();
      right = merge[1].get<std::string>();
    } else {
      auto p = merge.get<std::string>().find(' ');
      if (p == std::string::npos) {
        continue;
      }
      left = merge.get<std::string>().substr(0, p);
      right = merge.get<std::string>().substr(p + 1);
    }

    merge_rank_[Key(left, right)] = rank++;
  }

  for (const auto &item : root.at("added_tokens")) {
    int32_t id = item.at("id").get<int32_t>();
    std::string token = item.at("content").get<std::string>();
    token2id_[token] = id;
    added_token2id_[token] = id;

    if (id >= static_cast<int32_t>(id2token_.size())) {
      id2token_.resize(id + 1);
    }

    id2token_[id] = std::move(token);

    if (item.value("special", false)) {
      special_ids_.insert(id);
    }
  }

  pad_token_id_ = GetTokenId("<pad>");
  eos_token_id_ = GetTokenId("<eos>");
  bos_token_id_ = GetTokenId("<bos>");
  unk_token_id_ = GetTokenId("<unk>");

  for (int64_t id :
       {pad_token_id_, eos_token_id_, bos_token_id_, unk_token_id_}) {
    if (id >= 0) {
      special_ids_.insert(static_cast<int32_t>(id));
    }
  }
}

std::vector<std::string> T5Gemma2Tokenizer::Bpe(std::string_view piece) const {
  auto symbols = SplitUtf8Characters(piece);

  while (symbols.size() > 1) {
    int32_t rank = std::numeric_limits<int32_t>::max();
    size_t best = symbols.size();

    for (size_t i = 0; i + 1 < symbols.size(); ++i) {
      auto it = merge_rank_.find(Key(symbols[i], symbols[i + 1]));
      if (it != merge_rank_.end() && it->second < rank) {
        rank = it->second;
        best = i;
      }
    }

    if (best == symbols.size()) {
      break;
    }

    const std::string left = symbols[best];
    const std::string right = symbols[best + 1];
    std::vector<std::string> merged;
    merged.reserve(symbols.size());

    for (size_t i = 0; i < symbols.size();) {
      if (i + 1 < symbols.size() && symbols[i] == left &&
          symbols[i + 1] == right) {
        merged.push_back(left + right);
        i += 2;
      } else {
        merged.push_back(std::move(symbols[i]));
        ++i;
      }
    }

    symbols.swap(merged);
  }

  return symbols;
}

std::vector<int64_t> T5Gemma2Tokenizer::Encode(std::string_view text) const {
  std::vector<int64_t> ids;

  auto append_normal = [this, &ids](std::string_view part) {
    std::string normalized;
    normalized.reserve(part.size() * 2);

    auto flush = [&]() {
      for (const auto &piece : Bpe(normalized)) {
        auto it = token2id_.find(piece);
        if (it != token2id_.end()) {
          ids.push_back(it->second);
          continue;
        }

        for (unsigned char byte : piece) {
          char token[8];
          std::snprintf(token, sizeof(token), "<0x%02X>", byte);
          auto jt = token2id_.find(token);
          ids.push_back(jt == token2id_.end() ? unk_token_id_ : jt->second);
        }
      }

      normalized.clear();
    };

    for (const auto &character : SplitUtf8Characters(part)) {
      if (character == " ") {
        normalized += "▁";
      } else if (token2id_.count(character) != 0) {
        normalized += character;
      } else {
        flush();
        for (unsigned char byte : character) {
          char token[8];
          std::snprintf(token, sizeof(token), "<0x%02X>", byte);
          auto it = token2id_.find(token);
          ids.push_back(it == token2id_.end() ? unk_token_id_ : it->second);
        }
      }
    }

    flush();
  };

  size_t normal_start = 0;
  size_t pos = 0;

  while (pos < text.size()) {
    size_t best_length = 0;
    int32_t best_id = -1;
    for (const auto &item : added_token2id_) {
      const std::string &token = item.first;
      if (token.size() > best_length &&
          text.compare(pos, token.size(), token) == 0) {
        best_length = token.size();
        best_id = item.second;
      }
    }

    if (best_length == 0) {
      ++pos;
      continue;
    }

    if (pos > normal_start) {
      append_normal(text.substr(normal_start, pos - normal_start));
    }

    ids.push_back(best_id);
    pos += best_length;
    normal_start = pos;
  }

  if (normal_start < text.size()) {
    append_normal(text.substr(normal_start));
  }

  return ids;
}

void T5Gemma2Tokenizer::DecodeToken(int64_t token_id,
                                    std::string *bytes) const {
  if (token_id < 0 || token_id >= static_cast<int64_t>(id2token_.size())) {
    return;
  }

  const std::string &token = id2token_[token_id];
  if (token.size() == 6 && token[0] == '<' && token[1] == '0' &&
      token[2] == 'x' && token[5] == '>') {
    char *end = nullptr;
    uint32_t value = std::strtoul(token.c_str() + 3, &end, 16);

    if (end == token.c_str() + 5 && value <= 255) {
      bytes->push_back(static_cast<char>(value));
      return;
    }
  }
  for (const auto &part : SplitUtf8Characters(token)) {
    if (part == "▁") {
      bytes->push_back(' ');
    } else {
      bytes->append(part);
    }
  }
}

std::string T5Gemma2Tokenizer::Decode(
    const std::vector<int64_t> &token_ids) const {
  return Decode(token_ids, false);
}

std::string T5Gemma2Tokenizer::Decode(const std::vector<int64_t> &token_ids,
                                      bool skip_special_tokens) const {
  std::string out;
  std::string byte_group;

  // HF ByteFallback validates each consecutive group of byte tokens as a
  // whole. If invalid, every byte in that group becomes U+FFFD.
  auto flush_bytes = [&]() {
    if (IsUtf8(byte_group)) {
      out += byte_group;
    } else {
      for (size_t i = 0; i < byte_group.size(); ++i) {
        out += Utf32ToUtf8(0xfffd);
      }
    }

    byte_group.clear();
  };

  for (auto id : token_ids) {
    if (id < 0 || id >= static_cast<int64_t>(id2token_.size())) {
      continue;
    }

    if (skip_special_tokens &&
        special_ids_.count(static_cast<int32_t>(id)) != 0) {
      flush_bytes();
      continue;
    }

    const auto &token = id2token_[id];
    if (token.size() == 6 && token.compare(0, 3, "<0x") == 0 &&
        token.back() == '>') {
      DecodeToken(id, &byte_group);
    } else {
      flush_bytes();
      DecodeToken(id, &out);
    }
  }

  flush_bytes();
  return out;
}

std::string T5Gemma2Tokenizer::GetTokenStringStreaming(
    int64_t token_id, std::string *pending_bytes) const {
  if (!pending_bytes) {
    return "";
  }

  std::string result;

  if (token_id < 0 || token_id >= static_cast<int64_t>(id2token_.size())) {
    return result;
  }

  const auto &token = id2token_[token_id];
  bool is_byte = token.size() == 6 && token.compare(0, 3, "<0x") == 0 &&
                 token.back() == '>';

  if (!is_byte) {
    // A normal token ends a pending byte-fallback group. Do not let an
    // incomplete byte sequence suppress all subsequent normal tokens.
    for (size_t i = 0; i < pending_bytes->size(); ++i) {
      result += Utf32ToUtf8(0xfffd);
    }

    pending_bytes->clear();
    DecodeToken(token_id, &result);
    return result;
  }

  DecodeToken(token_id, pending_bytes);

  if (IsUtf8(*pending_bytes)) {
    result.swap(*pending_bytes);
  }

  return result;
}

int64_t T5Gemma2Tokenizer::GetTokenId(const std::string &token) const {
  auto it = token2id_.find(token);
  return it == token2id_.end() ? -1 : it->second;
}

#if __ANDROID_API__ >= 9
template T5Gemma2Tokenizer::T5Gemma2Tokenizer(
    AAssetManager *mgr, const std::string &tokenizer_json);
#endif

#if __OHOS__
template T5Gemma2Tokenizer::T5Gemma2Tokenizer(
    NativeResourceManager *mgr, const std::string &tokenizer_json);
#endif

}  // namespace sherpa_onnx
