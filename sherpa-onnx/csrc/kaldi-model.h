// sherpa-onnx/csrc/kaldi-model.h
//
// Copyright (c)  2026  Xiaomi Corporation
#ifndef SHERPA_ONNX_CSRC_KALDI_MODEL_H_
#define SHERPA_ONNX_CSRC_KALDI_MODEL_H_

#include <memory>
#include <utility>

#include "onnxruntime_cxx_api.h"  // NOLINT
#include "sherpa-onnx/csrc/kaldi-model-meta-data.h"
#include "sherpa-onnx/csrc/offline-model-config.h"

namespace khg {
class DiagGmm;
class IvectorExtractor;
struct OnlineIvectorExtractorConfig;
}  // namespace khg

namespace sherpa_onnx {
struct OnlineModelConfig;

// The acoustic model of an exported kaldi nnet3 model dir
// (scripts/vosk output).  Owns, for the lifetime of the recognizer:
//  - the ORT session over am/final.onnx (auto-picking am/final.int8.onnx
//    when present),
//  - the parsed metadata (ONNX metadata_props + conf/model.conf +
//    conf/mfcc.conf),
//  - the shared, read-only i-vector data (IvectorExtractor + UBM).
//
// HasStates() says which Run() to call: the two-argument one for
// non-recurrent nets (a pure function), or the three-argument one for
// recurrent nets, carrying the `state` in/out per stream.  Both are
// thread-safe for concurrent calls (ORT sessions are).
class KaldiModel {
 public:
  explicit KaldiModel(const OfflineModelConfig &config);
  explicit KaldiModel(const OnlineModelConfig &config);
  ~KaldiModel();

  const KaldiModelMetaData &Meta() const;

  // True if the net takes/returns a recurrent state.
  bool HasStates() const;

  /** Run the acoustic model over one window (non-recurrent nets).
   *
   * @param feats    [1, T, F] float32 MFCC rows (F = Meta().input_dim).
   * @param ivector  [1, T, S] float32 i-vectors (S = Meta().ivector_dim),
   *                 one row per input frame.
   *
   * @return log_probs [1, ceil(T/factor), num_pdfs].
   */
  Ort::Value Run(Ort::Value feats, Ort::Value ivector);

  /** Run the acoustic model over one window (recurrent nets).
   *
   * @param feats    [1, T, F] float32 MFCC rows (F = Meta().input_dim).
   * @param ivector  [1, T, S] float32 i-vectors (S = Meta().ivector_dim),
   *                 one row per input frame.
   * @param state    [1, state_rows, state_dim] carried between windows
   *                 (zero at the start of a stream).
   *
   * @return {log_probs [1, ceil(T/factor), num_pdfs], state_out}.
   */
  std::pair<Ort::Value, Ort::Value> Run(Ort::Value feats, Ort::Value ivector,
                                        Ort::Value state);

  // The shared, read-only i-vector data (borrowed by the per-stream
  // KaldiIvectorExtractorEngine; must outlive them).
  // The ORT allocator for tensors created around this model (e.g.
  // the recurrent state of a streaming decode).
  Ort::AllocatorWithDefaultOptions &Allocator();

  const khg::OnlineIvectorExtractorConfig &IvectorConfig() const;
  const khg::IvectorExtractor &Extractor() const;
  const khg::DiagGmm &Ubm() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_KALDI_MODEL_H_
