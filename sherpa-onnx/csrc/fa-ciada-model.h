// sherpa-onnx/csrc/fa-ciada-model.h
//
// Copyright (c)  2026  Xiaomi Corporation

#ifndef SHERPA_ONNX_CSRC_FA_CIADA_MODEL_H_
#define SHERPA_ONNX_CSRC_FA_CIADA_MODEL_H_

#include <stdint.h>

#include <memory>
#include <string>
#include <vector>

#include "sherpa-onnx/csrc/fa-ciada-search.h"
#include "sherpa-onnx/csrc/forced-aligner.h"

namespace sherpa_onnx {

// What the speech model gives for a recording, one row per 20 ms.
struct FaCiadaSpeech {
  int32_t num_rows = 0;

  // (num_rows, vocab_size). Column 0 is the blank.
  std::vector<float> log_probs;

  // (num_rows, layer_dim), in units of 1/32.
  std::vector<int8_t> layers;
};

// The networks of the neural forced aligner https://github.com/moglearn/ciada
//
//   speech.onnx  a zipformer CTC model whose units are IPA symbols
//   listen.onnx  reads the mel bands and what the speech model gives, and
//                describes every step of 5 ms
//   pairs.onnx   scores how well a step fits as the change from one phone of
//                the transcript to the next one
//
// Phones are not looked up in a fixed list. The networks read a description of
// a phone made from the features (place, manner, voicing, ...) of the IPA
// symbols in it, so any IPA phone can be used in a lexicon.
class FaCiadaModel {
 public:
  explicit FaCiadaModel(const ForcedAlignerConfig &config);

  template <typename Manager>
  FaCiadaModel(Manager *mgr, const ForcedAlignerConfig &config);

  ~FaCiadaModel();

  // @param samples 16 kHz samples
  FaCiadaSpeech RunSpeech(const float *samples, int32_t n) const;

  // @param mel It is returned by NormalizeCiadaMel()
  // @param speech It is returned by RunSpeech() for the same samples
  // @param phones Phones of the transcript in order
  // @param word_ids word_ids[k] is the index of the word that phones[k] is in
  // @param band Where to look for each phone
  FaCiadaScores RunScores(const std::vector<float> &mel,
                          const FaCiadaSpeech &speech,
                          const std::vector<std::string> &phones,
                          const std::vector<int32_t> &word_ids,
                          const FaCiadaBand &band) const;

  // Returns the columns of FaCiadaSpeech::log_probs that spell the phone.
  // It is empty if there is no IPA letter in the phone.
  std::vector<int32_t> GetUnits(const std::string &phone) const;

  // Returns the phone that a column of FaCiadaSpeech::log_probs stands for.
  const std::string &GetPhone(int32_t unit) const;

  // Whether a column of FaCiadaSpeech::log_probs is a phone and not the blank,
  // a special symbol, or a mark that belongs to a letter (e.g., length).
  bool IsPhone(int32_t unit) const;

  // Returns the usual length of a phone.
  FaCiadaPhoneLength GetLength(const std::string &phone) const;

  int32_t VocabSize() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_FA_CIADA_MODEL_H_
