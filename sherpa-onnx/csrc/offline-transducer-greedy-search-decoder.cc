// sherpa-onnx/csrc/offline-transducer-greedy-search-decoder.cc
//
// Copyright (c)  2023  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-transducer-greedy-search-decoder.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/math.h"
#include "sherpa-onnx/csrc/onnx-utils.h"
#include "sherpa-onnx/csrc/packed-sequence.h"
#include "sherpa-onnx/csrc/slice.h"

namespace sherpa_onnx {

bool IsJoinerOutputShapeValid(const std::vector<int64_t> &shape,
                              int32_t num_frames, int32_t vocab_size) {
  if (vocab_size <= 0 || num_frames < 0 || shape.empty()) {
    return false;
  }

  // The last dimension is the per-frame logit width and must match the
  // vocab_size declared in the decoder metadata.
  if (shape.back() != vocab_size) {
    return false;
  }

  if (num_frames == 0) {
    // An empty output is consistent regardless of where the zero
    // dimension sits; the product check below would reject a leading
    // non-zero dimension before reaching it.
    bool has_zero_dim = false;
    for (int64_t dim : shape) {
      if (dim < 0) {
        return false;
      }
      if (dim == 0) {
        has_zero_dim = true;
      }
    }
    return has_zero_dim;
  }

  // The buffer must hold exactly num_frames rows of vocab_size logits.
  // The division below guards the product against overflow.
  int64_t expected = static_cast<int64_t>(num_frames) * vocab_size;
  int64_t num_elements = 1;
  for (int64_t dim : shape) {
    if (dim < 0) {
      return false;
    }

    if (dim != 0 && num_elements > expected / dim) {
      return false;
    }
    num_elements *= dim;
  }

  return num_elements == expected;
}

std::vector<OfflineTransducerDecoderResult>
OfflineTransducerGreedySearchDecoder::Decode(Ort::Value encoder_out,
                                             Ort::Value encoder_out_length,
                                             OfflineStream **ss /*= nullptr*/,
                                             int32_t n /*= 0*/) {
  PackedSequence packed_encoder_out = PackPaddedSequence(
      model_->Allocator(), &encoder_out, &encoder_out_length);

  int32_t batch_size =
      static_cast<int32_t>(packed_encoder_out.sorted_indexes.size());

  int32_t vocab_size = model_->VocabSize();
  int32_t context_size = model_->ContextSize();

  std::vector<OfflineTransducerDecoderResult> ans(batch_size);
  for (auto &r : ans) {
    r.tokens.resize(context_size, -1);
    // 0 is the ID of the blank token
    r.tokens.back() = 0;
  }

  auto decoder_input = model_->BuildDecoderInput(ans, ans.size());
  Ort::Value decoder_out = model_->RunDecoder(std::move(decoder_input));

  int32_t start = 0;
  int32_t t = 0;
  for (auto n : packed_encoder_out.batch_sizes) {
    Ort::Value cur_encoder_out = packed_encoder_out.Get(start, n);
    Ort::Value cur_decoder_out = Slice(model_->Allocator(), &decoder_out, 0, n);
    start += n;
    Ort::Value logit = model_->RunJoiner(std::move(cur_encoder_out),
                                         std::move(cur_decoder_out));

    // vocab_size comes from the decoder.onnx metadata and is not validated
    // against the joiner output anywhere else. If a model pack declares a
    // larger vocab_size than the joiner actually emits, the loop below
    // would read and write past the end of the joiner output buffer (see
    // https://github.com/k2-fsa/sherpa-onnx/issues/3983). Fail loudly
    // instead of decoding over out-of-bounds memory.
    std::vector<int64_t> logit_shape =
        logit.GetTensorTypeAndShapeInfo().GetShape();
    if (!IsJoinerOutputShapeValid(logit_shape, n, vocab_size)) {
      std::ostringstream os;
      os << "vocab_size (" << vocab_size
         << ") from decoder.onnx metadata does not match the joiner output "
            "shape (";
      for (size_t i = 0; i != logit_shape.size(); ++i) {
        if (i != 0) {
          os << ", ";
        }
        os << logit_shape[i];
      }
      os << ") for " << n << " frame(s). The model files are inconsistent; "
         << "refusing to decode. Please check that the decoder.onnx "
         << "vocab_size metadata matches the joiner.onnx output width";
      SHERPA_ONNX_LOGE("%s", os.str().c_str());
      SHERPA_ONNX_EXIT(-1);
    }

    float *p_logit = logit.GetTensorMutableData<float>();
    bool emitted = false;
    for (int32_t i = 0; i != n; ++i) {
      if (blank_penalty_ > 0.0) {
        p_logit[0] -= blank_penalty_;  // assuming blank id is 0
      }

      LogSoftmax(p_logit, vocab_size);

      auto y = static_cast<int32_t>(std::distance(
          p_logit, std::max_element(p_logit, p_logit + vocab_size)));

      float log_prob = p_logit[y];

      p_logit += vocab_size;
      // blank id is hardcoded to 0
      // also, it treats unk as blank
      if (y != 0 && y != unk_id_) {
        ans[i].tokens.push_back(y);
        ans[i].timestamps.push_back(t);
        ans[i].ys_log_probs.push_back(log_prob);
        emitted = true;
      }
    }
    if (emitted) {
      Ort::Value decoder_input = model_->BuildDecoderInput(ans, n);
      decoder_out = model_->RunDecoder(std::move(decoder_input));
    }
    ++t;
  }

  for (auto &r : ans) {
    r.tokens = {r.tokens.begin() + context_size, r.tokens.end()};
  }

  std::vector<OfflineTransducerDecoderResult> unsorted_ans(batch_size);
  for (int32_t i = 0; i != batch_size; ++i) {
    unsorted_ans[packed_encoder_out.sorted_indexes[i]] = std::move(ans[i]);
  }

  return unsorted_ans;
}

}  // namespace sherpa_onnx
