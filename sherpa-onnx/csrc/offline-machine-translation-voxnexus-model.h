// sherpa-onnx/csrc/offline-machine-translation-voxnexus-model.h
//
// Copyright (c)  2026  Xiaomi Corporation
#ifndef SHERPA_ONNX_CSRC_OFFLINE_MACHINE_TRANSLATION_VOXNEXUS_MODEL_H_
#define SHERPA_ONNX_CSRC_OFFLINE_MACHINE_TRANSLATION_VOXNEXUS_MODEL_H_

#include <cstdint>
#include <memory>
#include <tuple>
#include <utility>

#include "onnxruntime_cxx_api.h"  // NOLINT
#include "sherpa-onnx/csrc/offline-machine-translation-model-config.h"
#include "sherpa-onnx/csrc/offline-machine-translation-voxnexus-model-meta-data.h"

namespace sherpa_onnx {

class OfflineMachineTranslationVoxNexusModel {
 public:
  /** Load the VoxNexus-MT encoder and decoder ONNX graphs. */
  explicit OfflineMachineTranslationVoxNexusModel(
      const OfflineMachineTranslationModelConfig &config);

  /** Load embedded-weight ONNX graphs from platform resources.
   * Resource paths are relative to the manager's resource root. Graphs using
   * external weight files must use the filesystem constructor instead.
   */
  template <typename Manager>
  OfflineMachineTranslationVoxNexusModel(
      Manager *mgr, const OfflineMachineTranslationModelConfig &config);

  /** Release the ONNX sessions and private implementation. */
  ~OfflineMachineTranslationVoxNexusModel();

  /** Run the encoder and return the cross-attention key/value tensors.
   * Takes ownership of the input tensor handles. Pass View() for inputs that
   * must be retained; their backing tensors must stay alive during this call.
   */
  std::pair<Ort::Value, Ort::Value> ForwardEncoder(
      Ort::Value tokens, Ort::Value attention_mask) const;

  /** Run one cached decoder step and return logits and updated caches.
   * Takes ownership of the input tensor handles. Pass View() for inputs that
   * must be retained; their backing tensors must stay alive during this call.
   */
  std::tuple<Ort::Value, Ort::Value, Ort::Value> ForwardDecoder(
      Ort::Value tokens, Ort::Value self_k, Ort::Value self_v,
      Ort::Value cross_k, Ort::Value cross_v, Ort::Value attention_mask,
      Ort::Value offset) const;

  /** Allocate a zero-initialized self-attention cache for batch_size items. */
  std::pair<Ort::Value, Ort::Value> GetInitialSelfKVCache(
      int32_t batch_size = 1) const;

  /** Return metadata read from the decoder graph. */
  const OfflineMachineTranslationVoxNexusModelMetaData &GetModelMetaData()
      const;

  /** Return the allocator used for temporary ONNX Runtime tensors. */
  OrtAllocator *Allocator() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_MACHINE_TRANSLATION_VOXNEXUS_MODEL_H_
