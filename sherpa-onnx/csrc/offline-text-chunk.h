// sherpa-onnx/csrc/offline-text-chunk.h
//
// Copyright (c)  2026  Xiaomi Corporation

#ifndef SHERPA_ONNX_CSRC_OFFLINE_TEXT_CHUNK_H_
#define SHERPA_ONNX_CSRC_OFFLINE_TEXT_CHUNK_H_

#include <cstddef>
#include <functional>
#include <string>
#include <string_view>

namespace sherpa_onnx {

/** A half-open byte range in the original UTF-8 source text.
 *
 * An empty range, where begin equals end, means that even the first source
 * character did not fit the requested limit. No source bytes are discarded.
 */
struct OfflineTextChunk {
  /// Inclusive starting byte offset in the original source text.
  size_t begin = 0;

  /// Exclusive ending byte offset. Equals begin when no nonempty chunk fits.
  size_t end = 0;

  /// True when the selected nonempty range ends with a newline ('\n').
  bool paragraph_end = false;
};

/** Find the next UTF-8-safe source chunk that satisfies a backend budget.
 *
 * The function examines at most max_candidate_bytes from begin, keeps UTF-8
 * code points intact, and prefers a sentence-ending punctuation boundary
 * anywhere in the candidate, followed by a paragraph or whitespace boundary
 * in the latter half. The fits callback is the authoritative check; callers
 * can use it to run their tokenizer and apply prompt-specific token limits.
 *
 * @param text The complete UTF-8 source text.
 * @param begin The byte offset at which to start searching.
 * @param max_candidate_bytes The maximum number of source bytes to examine.
 * @param fits A callback that returns true when a candidate fits the backend.
 *             The view is valid only for the duration of the callback.
 * @return A chunk with a half-open byte range in text. If no character fits,
 *         begin equals end and both are equal to the requested begin offset.
 */
OfflineTextChunk FindNextOfflineTextChunk(
    const std::string &text, size_t begin, size_t max_candidate_bytes,
    const std::function<bool(std::string_view)> &fits);

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_TEXT_CHUNK_H_
