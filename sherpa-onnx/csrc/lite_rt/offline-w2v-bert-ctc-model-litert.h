// sherpa-onnx/csrc/lite_rt/offline-w2v-bert-ctc-model-litert.h
//
// Copyright (c)  2026  graehl

#ifndef SHERPA_ONNX_CSRC_LITE_RT_OFFLINE_W2V_BERT_CTC_MODEL_LITERT_H_
#define SHERPA_ONNX_CSRC_LITE_RT_OFFLINE_W2V_BERT_CTC_MODEL_LITERT_H_

#include <memory>
#include <vector>

#include "onnxruntime_cxx_api.h"  // NOLINT
#include "sherpa-onnx/csrc/offline-ctc-model.h"
#include "sherpa-onnx/csrc/offline-model-config.h"

namespace sherpa_onnx {

// A w2v-BERT 2.0 CTC model (transformers' Wav2Vec2BertForCTC) run by LiteRT
// from one or more fixed-length .tflite files exported by
// scripts/w2v-bert/export_tflite.py
//
// It is built with -DSHERPA_ONNX_ENABLE_LITERT=ON and used when
// --provider=litert. --w2v-bert-ctc is the .tflite file; you can provide
// multiple files separated by commas.
//
// Each signature of each file is one fixed length P: it takes, by name,
// "input_features" float32 (1, P, 160) and "input_lengths" int32 (1), and
// returns "log_probs" float32 (1, F, vocab_size) and "log_probs_lengths"
// int32 (1), masking the padding itself. An utterance is run by the shortest
// signature whose P is no less than its number of input rows.
//
// See ../litert-config.h for how to select the CPU or the NPU.
class OfflineW2vBertCtcModelLiteRt : public OfflineCtcModel {
 public:
  explicit OfflineW2vBertCtcModelLiteRt(const OfflineModelConfig &config);
  ~OfflineW2vBertCtcModelLiteRt() override;

  // features: (1, T, 160), normalized and frame-paired by the recognizer;
  // features_length: int64 (1,).
  // Returns log probabilities (1, F, vocab_size) and valid frame count
  // int64 (1,).
  std::vector<Ort::Value> Forward(Ort::Value features,
                                  Ort::Value features_length) override;

  int32_t VocabSize() const override;
  OrtAllocator *Allocator() const override;
  int32_t SubsamplingFactor() const override;
  bool SupportBatchProcessing() const override { return false; }

  void NormalizeFeatures(float *features, int32_t num_frames,
                         int32_t feat_dim) const override;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_LITE_RT_OFFLINE_W2V_BERT_CTC_MODEL_LITERT_H_
