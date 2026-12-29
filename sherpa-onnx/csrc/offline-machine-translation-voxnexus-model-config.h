// sherpa-onnx/csrc/offline-machine-translation-voxnexus-model-config.h
//
// Copyright (c)  2026  Xiaomi Corporation
#ifndef SHERPA_ONNX_CSRC_OFFLINE_MACHINE_TRANSLATION_VOXNEXUS_MODEL_CONFIG_H_
#define SHERPA_ONNX_CSRC_OFFLINE_MACHINE_TRANSLATION_VOXNEXUS_MODEL_CONFIG_H_

#include <string>

#include "sherpa-onnx/csrc/parse-options.h"

namespace sherpa_onnx {

/** Paths to the VoxNexus ONNX encoder, decoder, and matching tokenizer.
 * External ONNX weight files must remain at the paths referenced by the graphs,
 * normally beside encoder.onnx and decoder.onnx in the downloaded package.
 */
struct OfflineMachineTranslationVoxNexusModelConfig {
  /// Path to the encoder ONNX graph.
  std::string encoder;

  /// Path to the decoder ONNX graph with KV-cache inputs and outputs.
  std::string decoder;

  /// Path to the matching Hugging Face tokenizer.json file.
  std::string tokenizer;

  /** Register VoxNexus model paths as command-line options. */
  void Register(ParseOptions *po);

  /** Validate the filesystem model paths. */
  bool Validate() const;

  /** Validate paths relative to a platform resource manager's resource root.
   * This loading path requires embedded-weight ONNX graphs. Graphs referencing
   * external weights must instead use filesystem paths and Validate().
   */
  template <typename Manager>
  bool Validate(Manager *mgr) const;

  /** Return a human-readable representation of this configuration. */
  std::string ToString() const;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_MACHINE_TRANSLATION_VOXNEXUS_MODEL_CONFIG_H_
