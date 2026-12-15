// sherpa-onnx/csrc/offline-punctuation-ct-transformer-segments.h
//
// Copyright (c)  2024  Xiaomi Corporation
#ifndef SHERPA_ONNX_CSRC_OFFLINE_PUNCTUATION_CT_TRANSFORMER_SEGMENTS_H_
#define SHERPA_ONNX_CSRC_OFFLINE_PUNCTUATION_CT_TRANSFORMER_SEGMENTS_H_

#include <cmath>
#include <cstdint>
#include <vector>

namespace sherpa_onnx {

// Runs `predict(start, end)` on overlapping windows of a token sequence and
// merges the results into one punctuation id per token.
//
// `predict(start, end)` must return end - start punctuation ids for the tokens
// in [start, end).
//
// A window is cut after the last sentence end (dot or question mark) it
// contains. Tokens after the cut are re-sent as the beginning of the next
// window. The last window is always flushed completely, so that no token is
// left without a punctuation id.
template <typename Predict>
std::vector<int32_t> CollectCtTransformerPunctuations(
    int32_t num_tokens, int32_t dot_id, int32_t quest_id, int32_t comma_id,
    Predict &&predict, int32_t segment_size = 20, int32_t max_len = 200) {
  int32_t num_segments = static_cast<int32_t>(
      std::ceil((static_cast<float>(num_tokens) + segment_size - 1) /
                segment_size));

  std::vector<int32_t> punctuations;
  int32_t last = -1;
  for (int32_t i = 0; i != num_segments; ++i) {
    int32_t this_start = i * segment_size;         // included
    int32_t this_end = this_start + segment_size;  // not included
    if (this_end > num_tokens) {
      this_end = num_tokens;
    }

    if (last != -1) {
      this_start = last;
    }

    int32_t len = this_end - this_start;
    std::vector<int32_t> this_punctuations = predict(this_start, this_end);

    int32_t dot_index = -1;
    int32_t comma_index = -1;

    for (int32_t m = static_cast<int32_t>(this_punctuations.size()) - 2;
         m >= 1; --m) {
      int32_t punct_id = this_punctuations[m];

      if (punct_id == dot_id || punct_id == quest_id) {
        dot_index = m;
        break;
      }

      if (comma_index == -1 && punct_id == comma_id) {
        comma_index = m;
      }
    }

    if (dot_index == -1 && len >= max_len && comma_index != -1) {
      dot_index = comma_index;
      this_punctuations[dot_index] = dot_id;
    }

    if (i == num_segments - 1) {
      // Always flush the last window completely. Cutting it at a sentence end
      // would silently drop the tokens after that sentence end.
      dot_index = static_cast<int32_t>(this_punctuations.size()) - 1;
    } else if (dot_index == -1) {
      if (last == -1) {
        last = this_start;
      }
    } else {
      last = this_start + dot_index + 1;
    }

    if (dot_index != -1) {
      punctuations.insert(punctuations.end(), this_punctuations.begin(),
                          this_punctuations.begin() + (dot_index + 1));
    }
  }

  return punctuations;
}

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_PUNCTUATION_CT_TRANSFORMER_SEGMENTS_H_
