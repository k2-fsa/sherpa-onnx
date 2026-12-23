// sherpa-onnx/csrc/offline-machine-translation-voxnexus-impl.h
//
// Copyright (c)  2026  Xiaomi Corporation
#ifndef SHERPA_ONNX_CSRC_OFFLINE_MACHINE_TRANSLATION_VOXNEXUS_IMPL_H_
#define SHERPA_ONNX_CSRC_OFFLINE_MACHINE_TRANSLATION_VOXNEXUS_IMPL_H_

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "sherpa-onnx/csrc/offline-machine-translation-impl.h"
#include "sherpa-onnx/csrc/offline-machine-translation-voxnexus-model.h"
#include "sherpa-onnx/csrc/t5gemma2-tokenizer.h"

namespace sherpa_onnx {

/** Request options resolved for one VoxNexus translation call.
 *
 * This class groups request-level settings so new VoxNexus options can be
 * added without expanding every translation helper's parameter list.
 */
class OfflineMachineTranslationVoxNexusOptions {
 public:
  /** Resolve configuration defaults and stream overrides. */
  static OfflineMachineTranslationVoxNexusOptions GetOptions(
      const OfflineMachineTranslationConfig &config,
      const OfflineTextStream &stream);

  /// Resolved source language tokenizer tag.
  std::string source_language;

  /// Resolved target language tokenizer tag.
  std::string target_language;

  /// Maximum encoder tokens allowed in one source chunk.
  int32_t max_source_tokens = 0;

  /// Maximum decoder tokens generated for one source chunk.
  int32_t max_new_tokens = 0;

  /// Whether source text may be split into multiple chunks. The stream option
  /// uses 0 to disable splitting and a nonzero integer to enable it.
  bool split_text = true;
};

class OfflineMachineTranslationVoxNexusImpl
    : public OfflineMachineTranslationImpl {
 public:
  /** Construct the VoxNexus backend and load its tokenizer and ONNX graphs. */
  explicit OfflineMachineTranslationVoxNexusImpl(
      const OfflineMachineTranslationConfig &config);

  /** Load embedded-weight ONNX graphs and tokenizer from platform resources.
   * Resource paths are relative to the manager's resource root. Graphs using
   * external weight files must use the filesystem constructor instead.
   */
  template <typename Manager>
  OfflineMachineTranslationVoxNexusImpl(
      Manager *mgr, const OfflineMachineTranslationConfig &config);

  /** Release the VoxNexus backend resources. */
  ~OfflineMachineTranslationVoxNexusImpl() override;

  /** Create an empty request stream. */
  std::unique_ptr<OfflineTextStream> CreateStream() const override;

  /** Translate one request stream with optional chunk progress callbacks. */
  void TranslateStream(OfflineTextStream *stream,
                       OfflineTranslationCallback callback,
                       void *user_data) const override;

 private:
  /** Check request defaults against the loaded decoder cache capacity. */
  void ValidateConfig() const;

  /** Validate source text, languages, and resolved token limits. */
  bool ValidateRequest(const OfflineTextStream &stream,
                       const OfflineMachineTranslationVoxNexusOptions &options,
                       OfflineTranslationResult *result) const;

  /** Translate bounded source chunks and update the accumulated result. */
  void TranslateChunks(const std::string &source_text,
                       const OfflineMachineTranslationVoxNexusOptions &options,
                       OfflineTranslationCallback callback, void *user_data,
                       OfflineTranslationResult *result) const;

  /** Resolve request options and translate bounded source chunks in order. */
  OfflineTranslationResult Translate(const OfflineTextStream &stream,
                                     const OfflineTranslationCallback &callback,
                                     void *user_data) const;

  /** Add VoxNexus language and sequence tokens around the encoded source. */
  std::vector<int64_t> BuildSourceIds(std::string_view text,
                                      const std::string &source_language,
                                      const std::string &target_language) const;

  /** Decode one cached decoder step and select its greedy token. */
  bool DecodeOneToken(int64_t token_id, int32_t offset, Ort::Value &cross_k,
                      Ort::Value &cross_v, Ort::Value &attention_mask,
                      Ort::Value *self_k, Ort::Value *self_v,
                      int64_t *next_token, std::string *error) const;

  /** Select the finite highest-scoring token from decoder logits. */
  bool SelectGreedyToken(const Ort::Value &logits, int64_t *token_id,
                         std::string *error) const;

  /** Greedily decode one source chunk until EOS or the output token limit. */
  bool TranslateChunk(const std::vector<int64_t> &source_ids,
                      int32_t max_new_tokens,
                      OfflineTranslationChunkResult *result,
                      std::string *error) const;

  OfflineMachineTranslationConfig config_;
  std::unique_ptr<OfflineMachineTranslationVoxNexusModel> model_;
  std::unique_ptr<T5Gemma2Tokenizer> tokenizer_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_MACHINE_TRANSLATION_VOXNEXUS_IMPL_H_
