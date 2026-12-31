// sherpa-onnx/csrc/forced-aligner.h
//
// Copyright (c)  2026  Xiaomi Corporation

#ifndef SHERPA_ONNX_CSRC_FORCED_ALIGNER_H_
#define SHERPA_ONNX_CSRC_FORCED_ALIGNER_H_

#include <stdint.h>

#include <memory>
#include <string>
#include <vector>

#include "sherpa-onnx/csrc/offline-stream.h"
#include "sherpa-onnx/csrc/parse-options.h"

namespace sherpa_onnx {

struct AlignmentInterval {
  /// Start time in seconds.
  float start = 0.0f;

  /// End time in seconds.
  float end = 0.0f;

  /// Label of this interval: the phone symbol in the "phones" tier or the
  /// word/character in the "words" tier. It is empty for a silence gap in
  /// the "words" tier: the intervals tile the whole utterance, so the gaps
  /// between words are reported as intervals with empty text.
  std::string text;
};

struct AlignmentTier {
  /// Tier name: exactly "phones" or "words"; never empty.
  std::string name;

  /// The intervals of this tier, in time order.
  std::vector<AlignmentInterval> intervals;
};

struct ForcedAlignmentResult {
  float duration = 0.0f;

  // tiers[0].name == "phones", tiers[1].name == "words"
  std::vector<AlignmentTier> tiers;

  // Praat TextGrid
  std::string ToTextGrid() const;
};

// Per-utterance / per-stream alignment knobs, following kalpy's GmmAligner
// defaults. A stream can override any of them via SetOption() before
// Compute(), e.g. SetOption("beam", "20").
struct ForcedAlignmentOptions {
  float beam = 10.0f;
  float retry_beam = 40.0f;
  float transition_scale = 1.0f;
  float self_loop_scale = 0.1f;
  float acoustic_scale = 0.1f;

  void Register(ParseOptions *po);
  std::string ToString() const;
};

struct ForcedAlignerConfig {
  /// Directory of one forced-alignment acoustic model.
  ///
  /// Required files of a model with model_type "mfa":
  ///   meta.json    [required] feature chain + silence/OOV parameters
  ///                (parsed once at construction, field by field)
  ///   final.alimdl [required] alignment model (kaldi format:
  ///                TransitionModel + AmDiagGmm; note: NOT final.mdl)
  ///   tree         [required] context dependency tree (ContextDependency)
  ///   lda.mat      [required iff the feature chain is splice+LDA]
  ///   phones.txt   [optional] phone table (falls back to the phones list
  ///                in meta.json when missing)
  ///   (final.mdl, phone_lm.fst, graphemes.txt, rules.yaml etc. are unused;
  ///   missing required files are reported by name)
  ///
  /// Required files of a model with model_type "ciada":
  ///   speech.onnx, listen.onnx, pairs.onnx
  std::string model_dir;

  /// Pronunciation dictionary, one pronunciation per line:
  ///   "key [probability columns ...] phone1 phone2 ..."
  /// Probability columns (floating point numbers between the key and the
  /// phones, e.g. MFA .dict files) are ignored. Several lines under one key
  /// = several pronunciations of the same word/character, and ALL are kept:
  /// parsing groups lines by key into a pronunciation list (identical phone
  /// sequences deduplicated) and each pronunciation becomes a parallel
  /// path in L.fst (acoustic selection). This is how Chinese polyphones
  /// avoid text-level guessing.
  /// NOTE: word intervals are recovered along the pronunciation path
  /// actually taken by the alignment; word boundaries are NOT counted with
  /// the phone count of the first pronunciation (pronunciations differ in
  /// length).
  /// Key shape depends on the language: English = words, Chinese = hanzi
  /// characters/phrases (hanzi-keyed, e.g.
  /// scripts/mfa/zh/lars76/*/lexicon.txt), other languages = their writing
  /// units.
  /// L.fst is not shipped with the model; it is built here in kaldi
  /// dictionary form (optional silence + word output symbols).
  std::string lexicon;

  /// Default alignment options; a stream can override them via SetOption().
  /// Used only by model_type "mfa".
  ForcedAlignmentOptions options;

  /// true to print debug information: model info while loading, per-utterance
  /// alignment info in Compute(). It can also be enabled for a single stream
  /// via SetOption("debug", "1").
  bool debug = false;

  /// Type of the acoustic model in model_dir:
  ///   "mfa"    a kaldi GMM model trained with the Montreal Forced Aligner.
  ///            It is the default, also when model_type is empty.
  ///   "ciada"  the neural aligner Ciada. One model for all languages; the
  ///            phones of the lexicon are IPA.
  std::string model_type;

  /// Number of threads of onnxruntime. Used only by model_type "ciada".
  int32_t num_threads = 1;

  /// Execution provider of onnxruntime. Used only by model_type "ciada".
  std::string provider = "cpu";

  void Register(ParseOptions *po);
  bool Validate() const;

  // Like Validate(), for model files given by a resource manager (Android
  // asset manager / OHOS native resource manager): model_dir and lexicon
  // are paths relative to the resource root.
  template <typename Manager>
  bool Validate(Manager *mgr) const;

  std::string ToString() const;
};

class ForcedAlignerImpl;

class ForcedAligner {
 public:
  explicit ForcedAligner(const ForcedAlignerConfig &config);

  // model_dir and lexicon are paths relative to the asset root.
  template <typename Manager>
  ForcedAligner(Manager *mgr, const ForcedAlignerConfig &config);

  ~ForcedAligner();

  // Alignment options can be overridden per stream via SetOption(); when
  // unset, the defaults of ForcedAlignerConfig::options are used.
  std::unique_ptr<OfflineStream> CreateStream() const;

  // text is the full utterance transcript. Hanzi text is tokenized per
  // character (multi-character dictionary keys give pronunciation context);
  // anything else is split on whitespace. With model_type "ciada", text in
  // Chinese or Japanese may also be split into words of the lexicon with
  // spaces. Alignment options are read from the stream via GetOptionFloat().
  // The stream is passed by pointer (house style).
  // Returns an empty result (no tiers) with a warning when the stream is
  // null, the text is empty, the stream has no features, or word boundaries
  // cannot be recovered from the alignment. With model_type "ciada", it is
  // also empty when the recording is shorter than 0.1 s or silent.
  //
  // It throws std::runtime_error if there is no alignment. With model_type
  // "ciada", that is when the recording is longer than 12 minutes or too short
  // for the text.
  ForcedAlignmentResult Compute(const OfflineStream *stream,
                                const std::string &text) const;

 private:
  std::unique_ptr<ForcedAlignerImpl> impl_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_FORCED_ALIGNER_H_
