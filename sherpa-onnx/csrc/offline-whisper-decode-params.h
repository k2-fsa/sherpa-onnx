// sherpa-onnx/csrc/offline-whisper-decode-params.h
//
// Copyright (c)  2026  Matias Lin

#ifndef SHERPA_ONNX_CSRC_OFFLINE_WHISPER_DECODE_PARAMS_H_
#define SHERPA_ONNX_CSRC_OFFLINE_WHISPER_DECODE_PARAMS_H_

#include <cstdint>
#include <string>
#include <vector>

namespace sherpa_onnx {

// Per-call inputs for decoding with Whisper. Fields that may differ between
// concurrent decodes (per-stream overrides) live here so they do not mutate
// the shared config_.
struct OfflineWhisperDecodeParams {
  // Effective language for this decode. Empty means auto-detect on
  // multilingual models and is ignored on non-multilingual models.
  std::string language;

  // Ordered metadata language IDs for automatic detection; empty means
  // unrestricted.
  std::vector<int32_t> language_candidate_ids;

  // Maximum number of tokens to generate per second of audio; the decode
  // stops after num_feature_frames / 100 * max_tokens_per_second tokens.
  // Scripts whose tokens are shorter than ~1/6 s of speech need a larger
  // value. Set via the per-stream option "max_tokens_per_second".
  int32_t max_tokens_per_second = 6;

  // Context token cap for this decode.
  // 0 (default): n_text_ctx / 2 (matches OpenAI Whisper's default sample_len).
  // < 0: full decoder context (n_text_ctx - initial_tokens.size() - 1).
  // > 0: explicit cap, clamped to n_text_ctx - initial_tokens.size() - 1.
  // Set via the per-stream option "max_context_tokens".
  int32_t max_context_tokens = 0;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_WHISPER_DECODE_PARAMS_H_
