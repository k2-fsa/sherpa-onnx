// sherpa-onnx/csrc/symbol-table.h
//
// Copyright (c)  2022-2023  Xiaomi Corporation

#ifndef SHERPA_ONNX_CSRC_SYMBOL_TABLE_H_
#define SHERPA_ONNX_CSRC_SYMBOL_TABLE_H_

#include <istream>
#include <string>
#include <unordered_map>
#include <vector>

namespace sherpa_onnx {

// The same token can be mapped to different integer IDs, so
// we need an id2token argument here.
std::unordered_map<std::string, int32_t> ReadTokens(
    std::istream &is,
    std::unordered_map<int32_t, std::string> *id2token = nullptr);

std::vector<int32_t> ConvertTokensToIds(
    const std::unordered_map<std::string, int32_t> &token2id,
    const std::vector<std::string> &tokens);

/// It manages mapping between symbols and integer IDs.
class SymbolTable {
 public:
  SymbolTable() = default;
  /// Construct a symbol table from a file or from a buffered string.
  /// Each line in the file contains two fields:
  ///
  ///    sym ID
  ///
  /// Fields are separated by space(s).
  explicit SymbolTable(const std::string &filename, bool is_file = true);

  template <typename Manager>
  SymbolTable(Manager *mgr, const std::string &filename);

  /// Return a string representation of this symbol table
  std::string ToString() const;

  /// Return the symbol corresponding to the given ID.
  const std::string operator[](int32_t id) const;
  /// Return the ID corresponding to the given symbol.
  int32_t operator[](const std::string &sym) const;

  /// Return true if there is a symbol with the given ID.
  bool Contains(int32_t id) const;

  /// Return true if there is a given symbol in the symbol table.
  bool Contains(const std::string &sym) const;

  // for tokens.txt from Whisper
  void ApplyBase64Decode();

  int32_t NumSymbols() const { return id2sym_.size(); }

  std::string DecodeByteBpe(const std::string &text) const;

  bool IsByteBpe() const { return is_bbpe_; }

  /// Return true if the tokens come from a BPE model, i.e., each token with
  /// more than two characters is a merge of single characters or tokens with
  /// smaller IDs. In unigram models, ▁THE may come before ▁TH and HE.
  bool IsBpe() const { return is_bpe_; }

  /// Read-only access to the symbol-to-id map (e.g. to derive model
  /// metadata such as canary language tokens from the loaded vocab).
  const std::unordered_map<std::string, int32_t> &sym2id() const {
    return sym2id_;
  }

 private:
  void Init(std::istream &is);

 private:
  std::unordered_map<std::string, int32_t> sym2id_;
  std::unordered_map<int32_t, std::string> id2sym_;

  // see https://github.com/k2-fsa/sherpa-onnx/issues/2524
  bool is_bpe_with_byte_fallback_ = false;

  // used only when is_bpe_with_byte_fallback_ is true. It is the ID
  // of <0x00> in tokens.txt
  int32_t id_for_0x00_ = 0;

  // true for byte BPE. false for non byte BPE.
  bool is_bbpe_ = false;

  // true if the ID of a token is also its merge priority
  bool is_bpe_ = false;
};

/// Create a symbol table from a tokens file or from an in-memory buffer.
/// If tokens_buf is non-empty, the symbols are loaded from tokens_buf and
/// tokens is ignored. Otherwise, tokens is treated as a file path.
inline SymbolTable LoadSymbolTable(const std::string &tokens,
                                   const std::string &tokens_buf) {
  if (!tokens_buf.empty()) {
    return SymbolTable(tokens_buf, /*is_file=*/false);
  }
  return SymbolTable(tokens, /*is_file=*/true);
}

/// Like LoadSymbolTable(), but reads the tokens file through a resource
/// manager (Android asset manager / OHOS native resource manager) when
/// tokens_buf is empty.
template <typename Manager>
SymbolTable LoadSymbolTable(Manager *mgr, const std::string &tokens,
                            const std::string &tokens_buf) {
  if (!tokens_buf.empty()) {
    return SymbolTable(tokens_buf, /*is_file=*/false);
  }
  return SymbolTable(mgr, tokens);
}

std::ostream &operator<<(std::ostream &os, const SymbolTable &symbol_table);

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_SYMBOL_TABLE_H_
