// sherpa-onnx/csrc/kaldi-decoder.cc
//
// Copyright (c)  2026  Xiaomi Corporation
#include "sherpa-onnx/csrc/kaldi-decoder.h"

#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "fst/extensions/ngram/ngram-fst.h"
#include "fst/matcher-fst.h"
#include "fst/register.h"
#include "kaldi-decoder/csrc/decodable-matrix.h"
#include "kaldi-decoder/csrc/decoder-wrappers.h"
#include "kaldi-decoder/csrc/lattice-faster-online-decoder.h"
#include "kaldi-hmm-gmm/csrc/hmm-utils.h"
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
  // Static archive consumers do not inherit CMake's whole-archive link flags.
  // Register these types here so reading Vosk graphs needs no dynamic plugins.
  static fst::FstRegisterer<fst::StdOLabelLookAheadFst> lookahead_registerer;
  static fst::FstRegisterer<fst::NGramFst<fst::StdArc>> ngram_registerer;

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

KaldiDecoder::KaldiDecoder(const std::string &model_dir) {
  std::string graph_dir = model_dir + "/graph";
  LoadGraph(graph_dir);
  if (!word_syms_) {
    LoadWordsTxt(graph_dir);
  }
  LoadTransitionModel(model_dir);
  LoadWordBoundary(graph_dir);
}

void KaldiDecoder::LoadWordBoundary(const std::string &graph_dir) {
  std::string path = graph_dir + "/phones/word_boundary.int";
  if (!FileExists(path)) {
    return;
  }
  auto is = OpenInputFile(path);
  if (!is.is_open()) {
    return;
  }
  // "phone-id kind" per line, kind in nonword|begin|end|internal|singleton
  int32_t phone = 0;
  std::string kind;
  std::vector<WordBoundaryKind> table;
  while (is >> phone >> kind) {
    if (phone < 0) {
      SHERPA_ONNX_LOGE("Bad phone id %d in %s", phone, path.c_str());
      return;
    }
    WordBoundaryKind k = WordBoundaryKind::kUnknown;
    if (kind == "nonword") {
      k = WordBoundaryKind::kNonword;
    } else if (kind == "begin") {
      k = WordBoundaryKind::kBegin;
    } else if (kind == "end") {
      k = WordBoundaryKind::kEnd;
    } else if (kind == "internal") {
      k = WordBoundaryKind::kInternal;
    } else if (kind == "singleton") {
      k = WordBoundaryKind::kSingleton;
    } else {
      SHERPA_ONNX_LOGE("Unknown kind '%s' in %s", kind.c_str(), path.c_str());
      return;
    }
    if (static_cast<int32_t>(table.size()) <= phone) {
      table.resize(phone + 1, WordBoundaryKind::kUnknown);
    }
    table[phone] = k;
  }
  word_boundary_ = std::move(table);
}

bool GroupPhonesIntoWords(
    const std::vector<std::pair<WordBoundaryKind, int32_t>> &phones,
    std::vector<std::pair<int32_t, int32_t>> *rows) {
  rows->clear();
  int32_t row = 0;
  int32_t first = -1;  // first row of the word being read, -1 if none
  for (const auto &p : phones) {
    int32_t n = p.second;
    switch (p.first) {
      case WordBoundaryKind::kBegin:
        if (first >= 0) {  // the previous word has no "end" phone
          return false;
        }
        first = row;
        break;
      case WordBoundaryKind::kEnd:
        if (first < 0) {
          return false;
        }
        rows->emplace_back(first, row + n);
        first = -1;
        break;
      case WordBoundaryKind::kSingleton:
        if (first >= 0) {
          return false;
        }
        rows->emplace_back(row, row + n);
        break;
      case WordBoundaryKind::kInternal:
        if (first < 0) {
          return false;
        }
        break;
      case WordBoundaryKind::kNonword:
        if (first >= 0) {
          return false;
        }
        break;
      default:
        return false;
    }
    row += n;
  }
  if (first >= 0) {
    rows->emplace_back(first, row);  // partial alignment: the word goes on
  }
  return true;
}

bool KaldiDecoder::WordSpans(const std::vector<int32_t> &alignment,
                             const std::vector<int32_t> &words,
                             std::vector<WordSpan> *spans) const {
  spans->clear();
  if (word_boundary_.empty()) {
    return false;
  }
  std::vector<int32_t> ids;
  for (int32_t w : words) {
    if (w != 0) {
      ids.push_back(w);
    }
  }
  if (ids.empty()) {
    return true;
  }

  // A partial alignment (streaming) may stop inside a phone: the split
  // is still produced, so the return value is not checked.
  std::vector<std::vector<int32_t>> split;
  khg::SplitToPhones(*trans_model_, alignment, &split);

  std::vector<std::pair<WordBoundaryKind, int32_t>> phones;
  phones.reserve(split.size());
  for (const auto &phone_tids : split) {
    if (phone_tids.empty()) {
      continue;
    }
    int32_t phone = trans_model_->TransitionIdToPhone(phone_tids[0]);
    WordBoundaryKind kind = phone < static_cast<int32_t>(word_boundary_.size())
                                ? word_boundary_[phone]
                                : WordBoundaryKind::kUnknown;
    phones.emplace_back(kind, static_cast<int32_t>(phone_tids.size()));
  }

  std::vector<std::pair<int32_t, int32_t>> rows;
  if (!GroupPhonesIntoWords(phones, &rows) || rows.size() != ids.size()) {
    return false;
  }
  spans->reserve(ids.size());
  for (size_t i = 0; i != ids.size(); ++i) {
    WordSpan span;
    span.word = WordsToText({ids[i]});
    span.first_row = rows[i].first;
    span.end_row = rows[i].second;
    spans->push_back(std::move(span));
  }
  return true;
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
    std::unique_ptr<khg::TransitionModel> trans_model,
    std::unique_ptr<fst::SymbolTable> word_syms)
    : decode_fst_(std::move(graph)),
      trans_model_(std::move(trans_model)),
      word_syms_(std::move(word_syms)) {}

KaldiDecoder::~KaldiDecoder() = default;

int32_t KaldiDecoder::NumPdfs() const { return trans_model_->NumPdfs(); }

std::string KaldiDecoder::WordsToText(const std::vector<int32_t> &words) const {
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
      text += ' ';
    }
    text += word;
  }
  return text;
}

std::string KaldiDecoder::Decode(const float *log_probs, int32_t num_rows,
                                 int32_t num_pdfs,
                                 const KaldiDecodeOptions &opts) const {
  return Decode(log_probs, num_rows, num_pdfs, opts, nullptr);
}

std::string KaldiDecoder::Decode(const float *log_probs, int32_t num_rows,
                                 int32_t num_pdfs,
                                 const KaldiDecodeOptions &opts,
                                 std::vector<WordSpan> *spans) const {
  if (spans) {
    spans->clear();
  }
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

  if (spans) {
    WordSpans(alignment, words, spans);
  }
  return WordsToText(words);
}

}  // namespace sherpa_onnx
