// sherpa-onnx/csrc/t5gemma2-tokenizer.h
//
// Copyright (c)  2026  Xiaomi Corporation

#ifndef SHERPA_ONNX_CSRC_T5GEMMA2_TOKENIZER_H_
#define SHERPA_ONNX_CSRC_T5GEMMA2_TOKENIZER_H_

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace sherpa_onnx {

// Tokenizer for T5Gemma 2's tokenizer.json BPE format, including byte fallback.
class T5Gemma2Tokenizer {
 public:
  explicit T5Gemma2Tokenizer(const std::string &tokenizer_json);

  template <typename Manager>
  T5Gemma2Tokenizer(Manager *mgr, const std::string &tokenizer_json);

  /** Encode UTF-8 text without retaining the input view. */
  std::vector<int64_t> Encode(std::string_view text) const;

  std::string Decode(const std::vector<int64_t> &token_ids) const;

  /** Decode token IDs to UTF-8, optionally removing tokenizer special tokens.
   * Invalid token IDs are ignored. Byte-fallback tokens are combined before
   * UTF-8 validation; invalid byte groups are replaced with U+FFFD.
   */
  std::string Decode(const std::vector<int64_t> &token_ids,
                     bool skip_special_tokens) const;

  std::string GetTokenStringStreaming(int64_t token_id,
                                      std::string *pending_bytes) const;

  int64_t GetTokenId(const std::string &token) const;

  int64_t GetEosTokenId() const { return eos_token_id_; }
  int64_t GetPadTokenId() const { return pad_token_id_; }
  int64_t GetBosTokenId() const { return bos_token_id_; }

 private:
  void Init(const std::string &content);

  std::vector<std::string> Bpe(std::string_view piece) const;

  void DecodeToken(int64_t token_id, std::string *bytes) const;

  int64_t eos_token_id_ = -1;
  int64_t pad_token_id_ = -1;
  int64_t bos_token_id_ = -1;
  int64_t unk_token_id_ = -1;

  std::unordered_map<std::string, int32_t> token2id_;
  std::unordered_map<std::string, int32_t> added_token2id_;
  std::vector<std::string> id2token_;
  std::unordered_set<int32_t> special_ids_;
  std::unordered_map<std::string, int32_t> merge_rank_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_T5GEMMA2_TOKENIZER_H_
