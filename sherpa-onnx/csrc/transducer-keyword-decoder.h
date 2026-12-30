// sherpa-onnx/csrc/transducer-keywords-decoder.h
//
// Copyright (c)  2023-2024  Xiaomi Corporation

#ifndef SHERPA_ONNX_CSRC_TRANSDUCER_KEYWORD_DECODER_H_
#define SHERPA_ONNX_CSRC_TRANSDUCER_KEYWORD_DECODER_H_

#include <deque>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/online-stream.h"
#include "sherpa-onnx/csrc/online-transducer-model.h"

namespace sherpa_onnx {

struct KeywordSpotterOwner;

// One complete match, independent of the live search state.
struct KeywordMatch {
  /// IDs of the matched tokens, without decoder context or blanks.
  std::vector<int64_t> tokens;

  /// Original label, empty when the text is derived from tokens.
  std::string keyword;

  /// Stream-relative output frame for each token, after subsampling.
  std::vector<int32_t> timestamps;
};

struct TransducerKeywordResult {
  /// Shared only with the spotter and its streams.
  std::shared_ptr<const KeywordSpotterOwner> owner;

  /// Output frames since the stream was created, including silence.
  int32_t frame_offset = 0;

  /// Consecutive blank frames on the best path.
  int32_t num_trailing_blanks = 0;

  /// Live beam, independent of the pending matches.
  Hypotheses hyps;

  /// Completed matches in frame order.
  std::deque<KeywordMatch> matches;

  /// The front match was returned to the caller during this decode step.
  bool reported = false;
};

class TransducerKeywordDecoder {
 public:
  TransducerKeywordDecoder(OnlineTransducerModel *model,
                           int32_t max_active_paths,
                           int32_t num_trailing_blanks, int32_t unk_id)
      : model_(model),
        max_active_paths_(max_active_paths),
        num_trailing_blanks_(num_trailing_blanks),
        unk_id_(unk_id) {}

  TransducerKeywordResult GetEmptyResult() const;

  void Decode(Ort::Value encoder_out, OnlineStream **ss,
              std::vector<TransducerKeywordResult> *result);

 private:
  OnlineTransducerModel *model_;  // Not owned

  int32_t max_active_paths_;
  int32_t num_trailing_blanks_;
  int32_t unk_id_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_TRANSDUCER_KEYWORD_DECODER_H_
