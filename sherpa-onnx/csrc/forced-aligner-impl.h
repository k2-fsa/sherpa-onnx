// sherpa-onnx/csrc/forced-aligner-impl.h
//
// Copyright (c)  2026  Xiaomi Corporation

#ifndef SHERPA_ONNX_CSRC_FORCED_ALIGNER_IMPL_H_
#define SHERPA_ONNX_CSRC_FORCED_ALIGNER_IMPL_H_

#include <memory>
#include <string>

#include "sherpa-onnx/csrc/forced-aligner.h"

namespace sherpa_onnx {

class ForcedAlignerImpl {
 public:
  virtual ~ForcedAlignerImpl() = default;

  static std::unique_ptr<ForcedAlignerImpl> Create(
      const ForcedAlignerConfig &config);

  template <typename Manager>
  static std::unique_ptr<ForcedAlignerImpl> Create(
      Manager *mgr, const ForcedAlignerConfig &config);

  virtual std::unique_ptr<OfflineStream> CreateStream() const = 0;

  virtual ForcedAlignmentResult Compute(const OfflineStream *stream,
                                        const std::string &text) const = 0;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_FORCED_ALIGNER_IMPL_H_
