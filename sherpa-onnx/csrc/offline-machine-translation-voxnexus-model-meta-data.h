// sherpa-onnx/csrc/offline-machine-translation-voxnexus-model-meta-data.h
//
// Copyright (c)  2026  Xiaomi Corporation
#ifndef SHERPA_ONNX_CSRC_OFFLINE_MACHINE_TRANSLATION_VOXNEXUS_MODEL_META_DATA_H_
#define SHERPA_ONNX_CSRC_OFFLINE_MACHINE_TRANSLATION_VOXNEXUS_MODEL_META_DATA_H_

#include <cstdint>

namespace sherpa_onnx {

/** Decoder graph metadata describing token IDs and attention-cache dimensions.
 * Dimension fields remain zero and token IDs remain -1 until initialized.
 * The model loader validates these fields before inference.
 */
struct OfflineMachineTranslationVoxNexusModelMetaData {
  /// Number of decoder transformer layers represented in the KV caches.
  int32_t num_decoder_layers = 0;

  /// Number of key/value attention heads per decoder layer.
  int32_t num_key_value_heads = 0;

  /// Number of floating-point elements per attention head and token position.
  int32_t head_dim = 0;

  /// Maximum number of decoder positions allocated in each self-attention
  /// cache. Bounds the permitted max_new_tokens setting.
  int32_t cache_capacity = 0;

  /// Decoder vocabulary size, equal to the final logits dimension.
  int32_t vocab_size = 0;

  /// Beginning-of-sequence token ID; -1 until metadata is loaded.
  int64_t bos_token_id = -1;

  /// End-of-sequence token ID that terminates decoding; -1 until loaded.
  int64_t eos_token_id = -1;

  /// Initial token fed to the decoder before generating output; -1 until
  /// loaded. This token is not counted as a generated output token.
  int64_t decoder_start_token_id = -1;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_MACHINE_TRANSLATION_VOXNEXUS_MODEL_META_DATA_H_
