// sherpa-onnx/csrc/t5gemma2-tokenizer.h
//
// Copyright (c)  2026  Xiaomi Corporation

#ifndef SHERPA_ONNX_CSRC_T5GEMMA2_TOKENIZER_H_
#define SHERPA_ONNX_CSRC_T5GEMMA2_TOKENIZER_H_

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace sherpa_onnx {

// Tokenizer for T5Gemma 2's tokenizer.json BPE format, including byte fallback.
class T5Gemma2Tokenizer {
 public:
  explicit T5Gemma2Tokenizer(const std::string &tokenizer_json);

  template <typename Manager>
  T5Gemma2Tokenizer(Manager *mgr, const std::string &tokenizer_json);

  std::vector<int64_t> Encode(const std::string &text) const;

  std::string Decode(const std::vector<int64_t> &token_ids) const;

  std::string GetTokenStringStreaming(int64_t token_id,
                                      std::string *pending_bytes) const;

  int64_t GetTokenId(const std::string &token) const;

  int64_t GetEosTokenId() const { return eos_token_id_; }
  int64_t GetPadTokenId() const { return pad_token_id_; }
  int64_t GetBosTokenId() const { return bos_token_id_; }

 private:
  void Init(const std::string &content);

  std::vector<std::string> Bpe(const std::string &piece) const;

  void DecodeToken(int64_t token_id, std::string *bytes) const;

  int64_t eos_token_id_ = -1;
  int64_t pad_token_id_ = -1;
  int64_t bos_token_id_ = -1;
  int64_t unk_token_id_ = -1;

  std::unordered_map<std::string, int32_t> token2id_;
  std::unordered_map<std::string, int32_t> added_token2id_;
  std::vector<std::string> id2token_;
  std::unordered_map<std::string, int32_t> merge_rank_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_T5GEMMA2_TOKENIZER_H_
