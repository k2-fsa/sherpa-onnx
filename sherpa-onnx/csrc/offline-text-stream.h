// sherpa-onnx/csrc/offline-text-stream.h
//
// Copyright (c)  2026  Xiaomi Corporation
#ifndef SHERPA_ONNX_CSRC_OFFLINE_TEXT_STREAM_H_
#define SHERPA_ONNX_CSRC_OFFLINE_TEXT_STREAM_H_

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace sherpa_onnx {

/** Translation output for one contiguous range of the source text.
 *
 * A chunk is a source segment chosen to fit the encoder token budget. It may
 * contain part of a sentence or several sentences. The splitter prefers
 * paragraph, sentence, and whitespace boundaries when possible.
 *
 * The translated text corresponds to the UTF-8 source range
 * [source_begin, source_end). For example:
 * @code
 * const std::string &source = stream->GetSourceText();
 * const auto &chunk = stream->GetResult().chunks.front();
 * std::string_view source_chunk(
 *     source.data() + chunk.source_begin,
 *     chunk.source_end - chunk.source_begin);
 * // source_chunk is the source text for chunk.text.
 * @endcode
 * The stream's source text must remain unchanged while these offsets are
 * being used.
 */
struct OfflineTranslationChunkResult {
  /// Inclusive starting byte offset in the original UTF-8 source text.
  int64_t source_begin = 0;

  /// Exclusive ending byte offset in the original UTF-8 source text.
  /// The range [source_begin, source_end) does not split UTF-8 code points.
  int64_t source_end = 0;

  /// Translated UTF-8 text, with special tokens removed during decoding.
  std::string text;

  /// Generated decoder token IDs, including EOS when it was generated.
  /// These exclude the initial decoder-start token supplied to the model.
  std::vector<int64_t> token_ids;

  /// Number of encoder input tokens, including model-specific prompt and
  /// special tokens, rather than only tokens from the source text.
  int64_t input_tokens = 0;

  /// Number of generated decoder tokens, including EOS when generated.
  /// Equals token_ids.size() for the VoxNexus backend.
  int64_t generated_tokens = 0;

  /// Why generation ended: "eos" when the model generated its end token, or
  /// "max_new_tokens" when it reached the output limit without EOS. An empty
  /// value means generation has not completed. A token-limited translation
  /// may be incomplete.
  std::string finish_reason;
};

/** The accumulated result of translating one OfflineTextStream.
 *
 * Completed chunks remain available when translation is cancelled, encounters
 * an error, or reaches a chunk's output token limit. Inspect complete,
 * cancelled, error, and individual chunk finish reasons to distinguish these
 * outcomes; a nonempty text does not imply that translation completed.
 */
struct OfflineTranslationResult {
  /// Combined UTF-8 translation of the processed chunks, in source order.
  /// The backend inserts separators between chunks as appropriate.
  std::string text;

  /// Resolved source language. VoxNexus reports the canonical tokenizer tag
  /// after alias resolution, for example "eng_Latn" for "en".
  std::string source_language;

  /// Resolved target language, for example "zho_Hans" for VoxNexus alias "zh".
  std::string target_language;

  /// Results of successfully decoded chunks, in source order. This includes
  /// chunks that reached their output token limit without generating EOS.
  std::vector<OfflineTranslationChunkResult> chunks;

  /// Sum of input_tokens across chunks, including each chunk's prompt and
  /// special tokens. Tokenization performed while choosing chunks is excluded.
  int64_t input_tokens = 0;

  /// Sum of generated_tokens across chunks, including generated EOS tokens.
  int64_t generated_tokens = 0;

  /// True when all source text was processed, every chunk ended with EOS,
  /// and no error or cancellation occurred. Empty valid input also completes.
  bool complete = false;

  /// True when a callback stopped translation before the next chunk, or a
  /// callback threw an exception. Reaching a token limit alone is not a
  /// cancellation. Returning zero after the final chunk does not cancel.
  bool cancelled = false;

  /// Error description, or an empty string when no error was reported.
  /// Cancellation and output token limits can leave this empty even when
  /// complete is false; inspect the other status fields and chunk results.
  std::string error;

  /** Serialize this result as an indented JSON object. */
  std::string AsJsonString() const;
};

/** A reusable request stream owning source text, options, and a result.
 * Options are string-valued so backends can add settings without changing
 * this type. Do not decode the same stream concurrently or recursively, or
 * destroy it while TranslateStream() or its callback is running.
 */
class OfflineTextStream {
 public:
  /** Create an empty stream with no source text or result. */
  OfflineTextStream();

  /** Destroy the stream and its private implementation. */
  ~OfflineTextStream();

  /** Replace the source text and clear the previous result.
   * Pass an rvalue to transfer its storage without copying the text.
   *
   * Previously obtained views, pointers, and iterators into the source text
   * may be invalidated. A reference returned by GetSourceText() still refers
   * to the stream's string object, but observes the replacement text.
   * Do not call this method during TranslateStream(), including from its
   * callback: translation reads directly from the stream's source storage.
   */
  void SetSourceText(std::string text);

  /** Return a read-only reference to the source text owned by this stream.
   *
   * The reference remains valid until the stream is destroyed. It is not a
   * snapshot: SetSourceText() replaces the contents of the referenced string
   * and may invalidate views, pointers, and iterators into its characters.
   * Copy the string when an independent snapshot or a longer lifetime is
   * required. Concurrent reads and writes to the same stream require caller
   * synchronization; a const reference does not make mutation thread-safe.
   */
  const std::string &GetSourceText() const;

  /** Set or replace a string-valued request option.
   * VoxNexus recognizes source_language, target_language, max_source_tokens,
   * max_new_tokens, and split_text. Options are resolved when decoding starts;
   * replacing source text preserves these options for the next request.
   */
  void SetOption(const std::string &key, const std::string &value);

  /** Return true when a request option has been assigned. */
  bool HasOption(const std::string &key) const;

  /** Return an option value, or an empty string when it is absent.
   * An existing option's reference remains valid until stream destruction,
   * but SetOption() for that key replaces its contents and may invalidate
   * character pointers and views. Copy the value to retain a snapshot.
   */
  const std::string &GetOption(const std::string &key) const;

  /** Return an integer option, or default_value when it is absent or invalid.
   */
  int32_t GetOptionInt(const std::string &key, int32_t default_value = 0) const;

  /** Return a floating-point option, or default_value when it is absent or
   * invalid. */
  float GetOptionFloat(const std::string &key, float default_value = 0) const;

  /** Store a translation result in this stream.
   * Pass an rvalue to transfer its strings and chunk storage without copying.
   */
  void SetResult(OfflineTranslationResult result);

  /** Return the result most recently stored in this stream.
   * The reference remains valid until stream destruction. SetSourceText(),
   * SetResult(), and TranslateStream() replace the referenced result's
   * contents; references or views into its strings and chunks may then be
   * invalidated. Copy the result to retain an independent snapshot.
   */
  const OfflineTranslationResult &GetResult() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_TEXT_STREAM_H_
