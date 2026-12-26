// sherpa-onnx/csrc/offline-machine-translation-impl.h
//
// Copyright (c)  2026  Xiaomi Corporation
#ifndef SHERPA_ONNX_CSRC_OFFLINE_MACHINE_TRANSLATION_IMPL_H_
#define SHERPA_ONNX_CSRC_OFFLINE_MACHINE_TRANSLATION_IMPL_H_

#include <memory>

#include "sherpa-onnx/csrc/offline-machine-translation.h"

namespace sherpa_onnx {

class OfflineMachineTranslationImpl {
 public:
  /** Destroy the selected model-specific implementation. */
  virtual ~OfflineMachineTranslationImpl() = default;

  /** Construct the backend selected by config. */
  static std::unique_ptr<OfflineMachineTranslationImpl> Create(
      const OfflineMachineTranslationConfig &config);

  /** Construct the selected backend from embedded-weight resource models.
   * Models referencing external weights must use filesystem paths instead.
   */
  template <typename Manager>
  static std::unique_ptr<OfflineMachineTranslationImpl> Create(
      Manager *mgr, const OfflineMachineTranslationConfig &config);

  /** Create an empty request stream owned by the caller. */
  virtual std::unique_ptr<OfflineTextStream> CreateStream() const = 0;

  /** Translate one stream and store its result in the stream. */
  virtual void TranslateStream(OfflineTextStream *stream,
                               OfflineTranslationCallback callback,
                               void *user_data) const = 0;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_MACHINE_TRANSLATION_IMPL_H_
