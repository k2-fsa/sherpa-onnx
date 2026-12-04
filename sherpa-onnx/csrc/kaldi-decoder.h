// sherpa-onnx/csrc/kaldi-decoder.h
//
// Copyright (c)  2026  Xiaomi Corporation
#ifndef SHERPA_ONNX_CSRC_KALDI_DECODER_H_
#define SHERPA_ONNX_CSRC_KALDI_DECODER_H_

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "fst/fst.h"
#include "fst/symbol-table.h"
#include "kaldi-decoder/csrc/transition-information.h"
#include "sherpa-onnx/csrc/kaldi-model-meta-data.h"
#include "sherpa-onnx/csrc/offline-stream.h"

namespace sherpa_onnx {

// Per-stream decode options.  The supported OfflineStream::SetOption()
// keys and their defaults are documented at ResolveKaldiDecodeOptions()
// in kaldi-decoder.cc.
struct KaldiDecodeOptions {
  float beam = 13.0f;
  int32_t max_active = 3000;
  int32_t min_active = 0;
  float lattice_beam = 8.0f;
  float acoustic_scale = 0.1f;
  float graph_scale = 0.9f;
};

// Resolve the per-stream options against the model defaults (the keys
// documented on KaldiDecodeOptions).
KaldiDecodeOptions ResolveKaldiDecodeOptions(const OfflineStream *stream,
                                             const KaldiModelMetaData &meta);

// The decoding resources of a model dir: the graph (HCLG, or the raw
// HCLr + Gr + disambig list for a lazy composition), the
// TransitionModel and the word symbols.  Shared across streams;
// Decode() keeps every mutable piece per utterance, so concurrent
// calls on different threads are safe.  One exception: for lgraph
// models the lazy composition caches expanded states as it is
// traversed, so Decode() serializes on a mutex in that case.  HCLG is
// a plain read-only FST: no lock is taken and concurrent decoding is
// fully parallel.
class KaldiDecoder {
 public:
  // model_dir: the exported model dir (graph/, am/transition_model.mdl).
  explicit KaldiDecoder(const std::string &model_dir);

  // From already-loaded parts (used by the unit tests).  `graph` must be
  // a read-only FST (no lazy composition): Decode() takes no lock.
  KaldiDecoder(
      std::unique_ptr<fst::Fst<fst::StdArc>> graph,
      std::unique_ptr<kaldi_decoder::TransitionInformation> trans_model,
      std::unique_ptr<fst::SymbolTable> word_syms);

  ~KaldiDecoder();

  // Number of pdfs of the TransitionModel; must equal the acoustic
  // model's num_pdfs.
  int32_t NumPdfs() const;

  /** Decode one utterance's rows.
   *
   * @param log_probs  num_rows x num_pdfs row-major float32 (the AM's
   *                   cropped output; row k anchors at frame k*factor).
   * @param num_rows   number of rows.
   * @param num_pdfs   width of each row (Meta().num_pdfs).
   * @param opts       per-stream decode options (ResolveKaldiDecodeOptions).
   *
   * @return the 1-best text: best path of the raw lattice with the
   *         graph cost scaled by opts.graph_scale; words joined by
   *         single spaces, word id 0 skipped, unknown ids as "<id>".
   */
  std::string Decode(const float *log_probs, int32_t num_rows, int32_t num_pdfs,
                     const KaldiDecodeOptions &opts) const;

 private:
  // graph/: HCLG.fst, or the lgraph trio (kept lazy)
  void LoadGraph(const std::string &graph_dir);

  // graph/words.txt, used only when the graph FST has no embedded
  // output symbol table
  void LoadWordsTxt(const std::string &graph_dir);

  // am/transition_model.mdl
  void LoadTransitionModel(const std::string &model_dir);

  // shared
  // The decoding graph, created ONCE and shared by every decode -- the
  // vosk/kaldi pattern (kaldi nnet3-latgen-faster-lookahead.cc: one
  // decode_fst per run, "delete this only after decoder goes out of
  // scope"; vosk-api: decode_fst_ is a Recognizer member built in its
  // ctor and kept for the Recognizer's lifetime; kaldi
  // nnet3-latgen-faster-parallel.cc: "multiple decoding threads
  // (using a shared decoding graph)").  For lgraph models it is the
  // lazy HCLr o Gr composition (it REFERENCES hcl_/gr_, kept alive
  // here too).
  std::unique_ptr<fst::Fst<fst::StdArc>> decode_fst_;
  std::unique_ptr<fst::Fst<fst::StdArc>> hcl_;  // lgraph inputs of the
  std::unique_ptr<fst::Fst<fst::StdArc>> gr_;   // composition
  std::vector<int32_t> disambig_;

  // True if decode_fst_ is the lazy HCLr o Gr composition: its
  // traversal caches expanded states (a mutable cache behind the
  // const Fst interface), so Decode() must hold decode_mutex_ for its
  // whole duration.  HCLG is read-only: no lock, fully concurrent.
  bool is_lazy_ = false;
  mutable std::mutex decode_mutex_;

  std::unique_ptr<kaldi_decoder::TransitionInformation> trans_model_;
  std::unique_ptr<fst::SymbolTable> word_syms_;  // graph; else words.txt
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_KALDI_DECODER_H_
