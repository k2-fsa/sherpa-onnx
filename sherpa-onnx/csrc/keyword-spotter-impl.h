// sherpa-onnx/csrc/keyword-spotter-impl.h
//
// Copyright (c)  2023-2024  Xiaomi Corporation

#ifndef SHERPA_ONNX_CSRC_KEYWORD_SPOTTER_IMPL_H_
#define SHERPA_ONNX_CSRC_KEYWORD_SPOTTER_IMPL_H_

#include <memory>
#include <string>
#include <vector>

#include "sherpa-onnx/csrc/keyword-spotter.h"
#include "sherpa-onnx/csrc/online-stream.h"

namespace sherpa_onnx {

// Streams can outlive their spotter. Keep its identity alive without
// retaining the model or relying on its address being unique over time.
struct KeywordSpotterOwner {};

class KeywordSpotterImpl {
 public:
  static std::unique_ptr<KeywordSpotterImpl> Create(
      const KeywordSpotterConfig &config);

  template <typename Manager>
  static std::unique_ptr<KeywordSpotterImpl> Create(
      Manager *mgr, const KeywordSpotterConfig &config);

  /// Effective feature frame shift in seconds, or zero for an invalid step.
  static float FeatureFrameShiftSeconds(const FeatureExtractorConfig &feat);

  virtual ~KeywordSpotterImpl() = default;

  const std::shared_ptr<const KeywordSpotterOwner> owner =
      std::make_shared<KeywordSpotterOwner>();

  virtual std::unique_ptr<OnlineStream> CreateStream() const = 0;

  virtual std::unique_ptr<OnlineStream> CreateStream(
      const std::string &keywords) const = 0;

  virtual bool IsReady(OnlineStream *s) const = 0;

  virtual void Reset(OnlineStream *s) const = 0;

  virtual void DecodeStreams(OnlineStream **ss, int32_t n) const = 0;

  virtual KeywordResult GetResult(OnlineStream *s) const = 0;

 protected:
  static void ValidateModelDimensions(int32_t context_size, int32_t vocab_size,
                                      int32_t chunk_size, int32_t chunk_shift);
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_KEYWORD_SPOTTER_IMPL_H_
