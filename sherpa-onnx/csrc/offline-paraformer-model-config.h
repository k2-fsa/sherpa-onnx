// sherpa-onnx/csrc/offline-paraformer-model-config.h
//
// Copyright (c)  2023  Xiaomi Corporation
#ifndef SHERPA_ONNX_CSRC_OFFLINE_PARAFORMER_MODEL_CONFIG_H_
#define SHERPA_ONNX_CSRC_OFFLINE_PARAFORMER_MODEL_CONFIG_H_

#include <string>

#include "sherpa-onnx/csrc/parse-options.h"
#include "sherpa-onnx/csrc/qnn-config.h"

namespace sherpa_onnx {

struct OfflineParaformerModelConfig {
  // for ascend npu,
  // model is "/path/to/encoder.om,/path/to/predictor.om,/path/to/decoder.om"
  //
  // for rknn,
  // model is
  // "/path/to/encoder.rknn,/path/to/predictor.rknn,/path/to/decoder.rknn"
  //
  // for qnn with shared libs, model is
  // model is
  // "/path/to/libencoder.so,/path/to/libpredictor.so,/path/to/libdecoder.so"
  std::string model;

  QnnConfig qnn_config;

  OfflineParaformerModelConfig() = default;
  explicit OfflineParaformerModelConfig(const std::string &model)
      : model(model) {}

  void Register(ParseOptions *po);
  bool Validate() const;

  // Like Validate(), for files given by a resource manager (Android asset
  // manager / OHOS native resource manager): paths are relative to the
  // resource root.
  template <typename Manager>
  bool Validate(Manager *mgr) const;

  std::string ToString() const;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_PARAFORMER_MODEL_CONFIG_H_
