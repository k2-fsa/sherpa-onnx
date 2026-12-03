// sherpa-onnx/csrc/kaldi-decoder.cc
//
// Copyright (c)  2026  Xiaomi Corporation
#include "sherpa-onnx/csrc/kaldi-decoder.h"

#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "kaldi-decoder/csrc/decodable-matrix.h"
#include "kaldi-decoder/csrc/decoder-wrappers.h"
#include "kaldi-decoder/csrc/lattice-faster-online-decoder.h"
#include "kaldi-hmm-gmm/csrc/transition-model.h"
#include "kaldi_native_io/csrc/io-funcs.h"
#include "kaldifst/csrc/fstext-utils.h"
#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"

namespace sherpa_onnx {

namespace {

// Generic reader: keeps each FST's NATIVE type.  lgraph models ship
// HCLr.fst as olabel_lookahead and Gr.fst as ngram; converting them
// (like ReadGraph's vector/const-only reader does) is not allowed --
// the composition needs the lookahead types, exactly as the vosk
// runtime reads them ("StdFst.read -- keep native type!").
std::unique_ptr<fst::Fst<fst::StdArc>> ReadFst(const std::string &path) {
  auto is = OpenInputFile(path, std::ios::binary);
  if (!is.is_open()) {
    SHERPA_ONNX_LOGE("Failed to open %s", path.c_str());
    SHERPA_ONNX_EXIT(-1);
  }
  std::unique_ptr<fst::Fst<fst::StdArc>> ans(
      fst::Fst<fst::StdArc>::Read(is, fst::FstReadOptions(path)));
  if (!ans) {
    SHERPA_ONNX_LOGE("Failed to read the FST '%s'", path.c_str());
    SHERPA_ONNX_EXIT(-1);
  }
  return ans;
}

}  // namespace

KaldiDecodeOptions ResolveKaldiDecodeOptions(const OfflineStream *stream,
                                             const KaldiModelMetaData &meta) {
  // Supported per-stream option keys (SetOption on the OfflineStream);
  // each default is the model's conf/model.conf value:
  //   "beam"           float  decoder beam
  //   "max_active"     int    max active tokens
  //   "min_active"     int    min active tokens
  //   "lattice_beam"   float  lattice beam
  //   "acoustic_scale" float  decodable scaling
  //   "graph_scale"    float  graph cost weight of the final best path
  // Unknown keys are ignored.
  KaldiDecodeOptions opts;
  opts.beam = meta.beam;
  opts.max_active = meta.max_active;
  opts.min_active = meta.min_active;
  opts.lattice_beam = meta.lattice_beam;
  opts.acoustic_scale = meta.acoustic_scale;

  if (stream->HasOption("beam")) {
    opts.beam = stream->GetOptionFloat("beam", opts.beam);
  }
  if (stream->HasOption("max_active")) {
    opts.max_active = stream->GetOptionInt("max_active", opts.max_active);
  }
  if (stream->HasOption("min_active")) {
    opts.min_active = stream->GetOptionInt("min_active", opts.min_active);
  }
  if (stream->HasOption("lattice_beam")) {
    opts.lattice_beam =
        stream->GetOptionFloat("lattice_beam", opts.lattice_beam);
  }
  if (stream->HasOption("acoustic_scale")) {
    opts.acoustic_scale =
        stream->GetOptionFloat("acoustic_scale", opts.acoustic_scale);
  }
  if (stream->HasOption("graph_scale")) {
    opts.graph_scale = stream->GetOptionFloat("graph_scale", opts.graph_scale);
  }
  return opts;
}

KaldiDecoder::KaldiDecoder(const std::string &model_dir) {
  std::string graph_dir = model_dir + "/graph";
  LoadGraph(graph_dir);
  if (!word_syms_) {
    LoadWordsTxt(graph_dir);
  }
  LoadTransitionModel(model_dir);
}

void KaldiDecoder::LoadGraph(const std::string &graph_dir) {
  std::string hclg_path = graph_dir + "/HCLG.fst";
  if (FileExists(hclg_path)) {
    decode_fst_ = ReadFst(hclg_path);
    if (decode_fst_->OutputSymbols()) {
      word_syms_ =
          std::make_unique<fst::SymbolTable>(*decode_fst_->OutputSymbols());
    }
    return;
  }
  // lgraph models: ONE lazy HCLr o Gr composition (never
  // materialized), created here once and shared by every decode --
  // like vosk's per-Recognizer decode_fst_ (built in the ctor,
  // kept across Reset()) and kaldi's lookahead tool (one decode_fst
  // per run)
  hcl_ = ReadFst(graph_dir + "/HCLr.fst");
  gr_ = ReadFst(graph_dir + "/Gr.fst");
  auto dis_is = OpenInputFile(graph_dir + "/disambig_tid.int");
  if (!dis_is.is_open()) {
    SHERPA_ONNX_LOGE("Failed to open %s",
                     (graph_dir + "/disambig_tid.int").c_str());
    SHERPA_ONNX_EXIT(-1);
  }
  int32_t id = 0;
  while (dis_is >> id) {
    disambig_.push_back(id);
  }
  decode_fst_ = std::unique_ptr<fst::Fst<fst::StdArc>>(
      fst::LookaheadComposeFst<fst::StdArc, int32_t>(*hcl_, *gr_, disambig_));
  is_lazy_ = true;
  if (gr_->OutputSymbols()) {
    // the composed FST keeps Gr's output symbols
    word_syms_ = std::make_unique<fst::SymbolTable>(*gr_->OutputSymbols());
  }
}

void KaldiDecoder::LoadWordsTxt(const std::string &graph_dir) {
  // fallback: graph/words.txt ("word id" per line)
  auto is = OpenInputFile(graph_dir + "/words.txt");
  if (!is.is_open()) {
    SHERPA_ONNX_LOGE("No word symbols: %s missing and the graph has none",
                     (graph_dir + "/words.txt").c_str());
    SHERPA_ONNX_EXIT(-1);
  }
  word_syms_ = std::make_unique<fst::SymbolTable>();
  std::string word;
  int64_t id = 0;
  while (is >> word >> id) {
    word_syms_->AddSymbol(word, id);
  }
}

void KaldiDecoder::LoadTransitionModel(const std::string &model_dir) {
  auto trans_model = std::make_unique<khg::TransitionModel>();
  std::string tm_path = model_dir + "/am/transition_model.mdl";
  auto is = OpenInputFile(tm_path, std::ios::binary);
  if (!is.is_open()) {
    SHERPA_ONNX_LOGE("Failed to open %s", tm_path.c_str());
    SHERPA_ONNX_EXIT(-1);
  }
  bool binary = false;
  if (!kaldiio::InitKaldiInputStream(is, &binary)) {
    SHERPA_ONNX_LOGE("Bad header in %s", tm_path.c_str());
    SHERPA_ONNX_EXIT(-1);
  }
  trans_model->Read(is, binary);
  trans_model_ = std::move(trans_model);
}

KaldiDecoder::KaldiDecoder(
    std::unique_ptr<fst::Fst<fst::StdArc>> graph,
    std::unique_ptr<kaldi_decoder::TransitionInformation> trans_model,
    std::unique_ptr<fst::SymbolTable> word_syms)
    : decode_fst_(std::move(graph)),
      trans_model_(std::move(trans_model)),
      word_syms_(std::move(word_syms)) {}

KaldiDecoder::~KaldiDecoder() = default;

int32_t KaldiDecoder::NumPdfs() const { return trans_model_->NumPdfs(); }

std::string KaldiDecoder::Decode(const float *log_probs, int32_t num_rows,
                                 int32_t num_pdfs,
                                 const KaldiDecodeOptions &opts) const {
  if (num_rows == 0) {
    return "";
  }

  // The lazy composition mutates its expansion cache on every
  // traversal (Expand during AdvanceDecoding and again in
  // GetRawLattice), so the whole decode must hold the lock.  HCLG is
  // read-only: no lock is taken, concurrent decoding stays fully
  // parallel.
  std::unique_lock<std::mutex> lock(decode_mutex_, std::defer_lock);
  if (is_lazy_) {
    lock.lock();
  }

  // ---- per-utterance state: just the decoder (kaldi's split: one
  // shared decoding graph, a fresh LatticeFaster decoder per
  // utterance; "delete this only after decoder goes out of scope") ----

  kaldi_decoder::LatticeFasterDecoderConfig cfg;
  cfg.beam = opts.beam;
  cfg.max_active = opts.max_active;
  cfg.min_active = opts.min_active;
  cfg.lattice_beam = opts.lattice_beam;

  kaldi_decoder::LatticeFasterOnlineDecoder decoder(*decode_fst_, cfg);
  decoder.InitDecoding();

  // the decodable keeps a pointer to this matrix: keep it alive above
  khg::FloatMatrix likes =
      Eigen::Map<const khg::FloatMatrix>(log_probs, num_rows, num_pdfs);
  kaldi_decoder::DecodableMatrixScaledMapped decodable(*trans_model_, likes,
                                                       opts.acoustic_scale);
  decoder.AdvanceDecoding(&decodable);
  decoder.FinalizeDecoding();

  fst::Lattice lat;
  if (!decoder.GetRawLattice(&lat, true)) {
    return "";
  }
  std::vector<int32_t> alignment;
  std::vector<int32_t> words;
  if (!kaldi_decoder::LatticeBestPath(lat, opts.graph_scale, 1.0f, &alignment,
                                      &words, nullptr)) {
    return "";
  }

  std::string text;
  for (int32_t w : words) {
    if (w == 0) {
      continue;
    }
    std::string word = word_syms_->Find(w);
    if (word.empty()) {
      word = "<" + std::to_string(w) + ">";
    }
    if (!text.empty()) {
      text += " ";
    }
    text += word;
  }
  return text;
}

}  // namespace sherpa_onnx
