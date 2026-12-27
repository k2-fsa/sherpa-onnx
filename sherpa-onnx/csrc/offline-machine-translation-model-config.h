// sherpa-onnx/csrc/offline-machine-translation-model-config.h
//
// Copyright (c)  2026  Xiaomi Corporation
#ifndef SHERPA_ONNX_CSRC_OFFLINE_MACHINE_TRANSLATION_MODEL_CONFIG_H_
#define SHERPA_ONNX_CSRC_OFFLINE_MACHINE_TRANSLATION_MODEL_CONFIG_H_

#include <cstdint>
#include <string>

#include "sherpa-onnx/csrc/offline-machine-translation-voxnexus-model-config.h"
#include "sherpa-onnx/csrc/parse-options.h"

namespace sherpa_onnx {

/** Model selection and ONNX Runtime execution settings for translation. */
struct OfflineMachineTranslationModelConfig {
  /// VoxNexus model paths; all three paths are required for this backend.
  OfflineMachineTranslationVoxNexusModelConfig voxnexus;

  /// Number of ONNX Runtime intra-op threads; must be positive. Default: 1.
  int32_t num_threads = 1;

  /// ONNX Runtime execution provider, such as "cpu", "cuda", or "coreml".
  /// Availability depends on the ONNX Runtime build. Default: "cpu".
  std::string provider = "cpu";

  /// Enable diagnostic logging while configuring model execution.
  bool debug = false;

  /** Register model and execution options as command-line options. */
  void Register(ParseOptions *po);

  /** Validate the selected model and execution settings. */
  bool Validate() const;

  /** Validate the selected model with a platform resource manager. */
  template <typename Manager>
  bool Validate(Manager *mgr) const;

  /** Return a human-readable representation of this configuration. */
  std::string ToString() const;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_MACHINE_TRANSLATION_MODEL_CONFIG_H_
