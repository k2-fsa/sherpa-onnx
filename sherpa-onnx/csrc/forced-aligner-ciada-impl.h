// sherpa-onnx/csrc/forced-aligner-ciada-impl.h
//
// Copyright (c)  2026  Xiaomi Corporation

#ifndef SHERPA_ONNX_CSRC_FORCED_ALIGNER_CIADA_IMPL_H_
#define SHERPA_ONNX_CSRC_FORCED_ALIGNER_CIADA_IMPL_H_

#include <stdint.h>

#include <memory>
#include <string>
#include <vector>

#include "sherpa-onnx/csrc/fa-ciada-model.h"
#include "sherpa-onnx/csrc/fa-lexicon.h"
#include "sherpa-onnx/csrc/forced-aligner-impl.h"
#include "sherpa-onnx/csrc/forced-aligner.h"

namespace sherpa_onnx {

class ForcedAlignerCiadaImpl : public ForcedAlignerImpl {
 public:
  explicit ForcedAlignerCiadaImpl(const ForcedAlignerConfig &config);

  template <typename Manager>
  ForcedAlignerCiadaImpl(Manager *mgr, const ForcedAlignerConfig &config);

  std::unique_ptr<OfflineStream> CreateStream() const override;

  ForcedAlignmentResult Compute(const OfflineStream *stream,
                                const std::string &text) const override;

 private:
  // The phones of each word, as they are said in the recording. It is empty if
  // the recording is too short for the text.
  std::vector<std::vector<std::string>> GetPhones(
      const std::vector<std::string> &words, const FaCiadaSpeech &speech) const;

  // The phones that the speech model gives in the rows [begin, end)
  std::vector<std::string> GetHeardPhones(const FaCiadaSpeech &speech,
                                          int32_t begin, int32_t end) const;

  // The rows in which the speech model has each phone. It is empty if the
  // recording is too short for the phones.
  std::vector<FaCiadaChoice> FindPhones(const std::vector<std::string> &phones,
                                        const FaCiadaSpeech &speech) const;

  ForcedAlignerConfig config_;
  FaCiadaModel model_;
  FaLexicon lexicon_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_FORCED_ALIGNER_CIADA_IMPL_H_
