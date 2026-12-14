// sherpa-onnx/csrc/offline-tts-frontend.h
//
// Copyright (c)  2023  Xiaomi Corporation

#ifndef SHERPA_ONNX_CSRC_OFFLINE_TTS_FRONTEND_H_
#define SHERPA_ONNX_CSRC_OFFLINE_TTS_FRONTEND_H_
#include <cstdint>
#include <istream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/offline-tts-kitten-model-meta-data.h"
#include "sherpa-onnx/csrc/offline-tts-vits-model-meta-data.h"

namespace sherpa_onnx {

struct TokenIDs {
  TokenIDs() = default;

  /*implicit*/ TokenIDs(std::vector<int64_t> tokens)  // NOLINT
      : tokens{std::move(tokens)} {}

  /*implicit*/ TokenIDs(const std::vector<int32_t> &tokens)  // NOLINT
      : tokens{tokens.begin(), tokens.end()} {}

  TokenIDs(std::vector<int64_t> tokens,  // NOLINT
           std::vector<int64_t> tones)   // NOLINT
      : tokens{std::move(tokens)}, tones{std::move(tones)} {}

  std::string ToString() const;

  std::vector<int64_t> tokens;

  // Used only in MeloTTS
  std::vector<int64_t> tones;
};

class OfflineTtsFrontend {
 public:
  virtual ~OfflineTtsFrontend() = default;

  /** Convert a string to token IDs.
   *
   * @param text The input text.
   *             Example 1: "This is the first sample sentence; this is the
   *             second one." Example 2: "这是第一句。这是第二句。"
   * @param voice Optional voice identifier.
   *
   * @return Return a vector-of-vector of token IDs. Each subvector contains
   *         a sentence that can be processed independently.
   *         If a frontend does not support splitting the text into sentences,
   *         the resulting vector contains only one subvector.
   */
  virtual std::vector<TokenIDs> ConvertTextToTokenIds(
      const std::string &text, const std::string &voice = "") const = 0;
};

// Tokenization utilities (no espeak-ng dependency)

std::unordered_map<char32_t, int32_t> ReadPiperTokens(std::istream &is);

std::vector<int64_t> PiperPhonemesToIdsVits(
    const std::unordered_map<char32_t, int32_t> &token2id,
    const std::vector<char32_t> &phonemes, bool is_inflect);

std::vector<std::vector<int64_t>> PiperPhonemesToIdsMatcha(
    const std::unordered_map<char32_t, int32_t> &token2id,
    const std::vector<char32_t> &phonemes, bool use_eos_bos,
    bool debug = false, int32_t max_token_len = 400);

std::vector<std::vector<int64_t>> PiperPhonemesToIdsKitten(
    const std::unordered_map<char32_t, int32_t> &token2id,
    const std::vector<char32_t> &phonemes,
    const OfflineTtsKittenModelMetaData &meta_data);

// Splits a padded Kokoro token sequence [pad, t_0, ..., t_{n-1}, pad] so that
// every returned chunk has at most |max_inner_len| inner tokens (excluding the
// leading and trailing pad tokens). Prefers splitting right after the last
// token in |break_ids| within each window and falls back to a hard cut at
// |max_inner_len| when none is present.
std::vector<std::vector<int64_t>> SplitKokoroTokenIds(
    const std::vector<int64_t> &ids, int32_t max_inner_len,
    const std::unordered_set<int64_t> &break_ids = {});

std::vector<int64_t> CoquiPhonemesToIds(
    const std::unordered_map<char32_t, int32_t> &token2id,
    const std::vector<char32_t> &phonemes,
    const OfflineTtsVitsModelMetaData &vits_meta_data);

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_TTS_FRONTEND_H_
