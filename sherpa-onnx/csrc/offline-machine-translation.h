// sherpa-onnx/csrc/offline-machine-translation.h
//
// Copyright (c)  2026  Xiaomi Corporation
#ifndef SHERPA_ONNX_CSRC_OFFLINE_MACHINE_TRANSLATION_H_
#define SHERPA_ONNX_CSRC_OFFLINE_MACHINE_TRANSLATION_H_

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "sherpa-onnx/csrc/offline-machine-translation-model-config.h"
#include "sherpa-onnx/csrc/offline-text-stream.h"
#include "sherpa-onnx/csrc/parse-options.h"

namespace sherpa_onnx {

/** Default translation settings, overridable by individual stream options. */
struct OfflineMachineTranslationConfig {
  /// Model paths and ONNX Runtime execution settings.
  OfflineMachineTranslationModelConfig model_config;

  /// Source language; required here or via the stream's source_language option.
  /// VoxNexus accepts aliases such as "en" and canonical tags like "eng_Latn".
  std::string source_language;

  /// Target language; required here or via the stream's target_language option.
  /// VoxNexus accepts "zh" for Simplified Chinese and "zh-Hant" for Traditional
  /// Chinese, as well as canonical tags such as "zho_Hans" and "zho_Hant".
  std::string target_language;

  /// Maximum encoder tokens per chunk, including prompt and special tokens.
  /// VoxNexus requires at least 5. Stream option: max_source_tokens.
  int32_t max_source_tokens = 256;

  /// Maximum decoder tokens generated per chunk, including EOS if generated.
  /// Must be positive and fit the model's cache capacity. Reaching this limit
  /// without EOS leaves the result incomplete. Stream option: max_new_tokens.
  int32_t max_new_tokens = 512;

  /// Split long source text into chunks that fit max_source_tokens. If false,
  /// reject input exceeding that budget. Stream option: split_text.
  bool split_text = true;

  /** Register translation, model, and chunking options. */
  void Register(ParseOptions *po);

  /** Validate the translation and model configuration. */
  bool Validate() const;

  /** Validate the configuration with a platform resource manager. */
  template <typename Manager>
  bool Validate(Manager *mgr) const;

  /** Return a human-readable representation of this configuration. */
  std::string ToString() const;
};

/** Called after each completed source chunk.
 *
 * The second argument is source progress in the range [0, 1]. Return zero to
 * stop before the next chunk; return a nonzero value to continue.
 * The third argument is the caller-owned user_data passed to TranslateStream().
 * The chunk reference is valid only during the callback; copy it to retain it.
 */
using OfflineTranslationCallback = std::function<int32_t(
    const OfflineTranslationChunkResult &, float, void *)>;

class OfflineMachineTranslationImpl;

class OfflineMachineTranslation {
 public:
  /** Load the configured machine-translation model. */
  explicit OfflineMachineTranslation(
      const OfflineMachineTranslationConfig &config);

  /** Load embedded-weight ONNX graphs and tokenizer from platform resources.
   * Resource paths are relative to the manager's resource root. Graphs using
   * external weight files must use the filesystem constructor instead.
   */
  template <typename Manager>
  OfflineMachineTranslation(Manager *mgr,
                            const OfflineMachineTranslationConfig &config);

  /** Release the model and its private implementation. */
  ~OfflineMachineTranslation();

  /** Create a stream for one translation request. */
  std::unique_ptr<OfflineTextStream> CreateStream() const;

  /** Translate one stream, invoking callback once after each chunk.
   *
   * user_data is passed unchanged to each callback and defaults to nullptr.
   * The caller retains ownership and must keep it valid until this synchronous
   * call returns. The translator neither stores nor frees the pointer.
   * The stream must remain alive and its source text must not be replaced
   * during this call, including from the callback. Decoding the same stream
   * concurrently or recursively is not supported.
   */
  void TranslateStream(OfflineTextStream *stream,
                       OfflineTranslationCallback callback = nullptr,
                       void *user_data = nullptr) const;

 private:
  std::unique_ptr<OfflineMachineTranslationImpl> impl_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_MACHINE_TRANSLATION_H_
