// sherpa-onnx/csrc/offline-transducer-greedy-search-decoder.cc
//
// Copyright (c)  2023  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-transducer-greedy-search-decoder.h"

#include <algorithm>
#include <array>
#include <iterator>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/math.h"
#include "sherpa-onnx/csrc/onnx-utils.h"
#include "sherpa-onnx/csrc/packed-sequence.h"
#include "sherpa-onnx/csrc/slice.h"

namespace sherpa_onnx {

// TDT and TinyASR RNN-T can emit multiple tokens per frame. Each utterance
// advances independently and may have its own LSTM state.
static std::vector<OfflineTransducerDecoderResult> DecodeUnpacked(
    OfflineTransducerModel *model, Ort::Value *encoder_out,
    const Ort::Value &encoder_out_length, int32_t n, float blank_penalty) {
  const auto info = encoder_out->GetTensorTypeAndShapeInfo();
  const auto shape = info.GetShape();
  const auto length_shape =
      encoder_out_length.GetTensorTypeAndShapeInfo().GetShape();

  // DecodeStreams expects one result per input, even for a bad model output.
  if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
      shape.size() != 3 || shape[2] == 0 || length_shape.size() != 1 ||
      length_shape[0] != shape[0] || (n > 0 && shape[0] != n)) {
    SHERPA_ONNX_LOGE("Expected encoder output [N, T, C] and lengths [N]");
    const auto count = n == 0 && !shape.empty() ? shape[0] : n;
    return std::vector<OfflineTransducerDecoderResult>(count);
  }

  const auto *lengths = encoder_out_length.GetTensorData<int64_t>();
  const std::array<int64_t, 2> frame_shape{1, shape[2]};
  auto memory =
      Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
  auto *data = encoder_out->GetTensorMutableData<float>();
  const int32_t vocab_size = model->VocabSize();
  const int32_t num_durations = model->NumDurations();
  const size_t num_logits = static_cast<size_t>(vocab_size) + num_durations;
  const int32_t context_size = model->ContextSize();
  const std::array<int64_t, 2> history_shape{1, context_size};

  std::vector<OfflineTransducerDecoderResult> results(shape[0]);
  for (int32_t i = 0; i < shape[0]; ++i) {
    if (lengths[i] < 0 || lengths[i] > shape[1] || lengths[i] > INT32_MAX) {
      SHERPA_ONNX_LOGE("Invalid encoder length for stream %d", i);
      continue;
    }
    if (lengths[i] == 0) {
      continue;
    }

    auto &r = results[i];
    // Start with an all-blank history.
    r.tokens.resize(context_size, 0);
    Ort::Value state{nullptr};
    auto predict = [&]() {
      auto history = Ort::Value::CreateTensor<int64_t>(
          memory, r.tokens.data() + r.tokens.size() - context_size,
          context_size, history_shape.data(), history_shape.size());
      return model->RunDecoder(std::move(history), &state);
    };
    auto prediction = predict();
    int32_t repeats = 0;
    for (int64_t t = 0; t < lengths[i];) {
      auto frame = Ort::Value::CreateTensor<float>(
          memory, data + (i * shape[1] + t) * shape[2], shape[2],
          frame_shape.data(), frame_shape.size());
      auto logits = model->RunJoiner(std::move(frame), View(&prediction));
      // A dynamic joiner must also return one row of float logits per frame.
      auto output = logits.GetTensorTypeAndShapeInfo();
      if (output.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
          output.GetElementCount() != num_logits) {
        SHERPA_ONNX_LOGE("Invalid joiner output for stream %d", i);
        r = {};
        break;
      }

      auto *p = logits.GetTensorMutableData<float>();
      if (blank_penalty > 0.0) {
        p[0] -= blank_penalty;
      }

      int32_t token =
          static_cast<int32_t>(std::max_element(p, p + vocab_size) - p);
      int32_t step = token == 0 ? 1 : 0;
      if (num_durations != 0) {
        // A blank chooses the best strictly positive duration.
        const auto *durations = p + vocab_size;
        const auto *best = std::max_element(durations + (token == 0),
                                            durations + num_durations);
        step = static_cast<int32_t>(best - durations);
      }

      if (token != 0) {
        LogSoftmax(p, vocab_size);
        r.tokens.push_back(token);
        r.timestamps.push_back(t);
        if (num_durations != 0) {
          r.durations.push_back(step);
        }
        r.ys_log_probs.push_back(p[token]);
        prediction = predict();
      }

      // TinyASR RNN-T allows three emissions per frame, TDT five with step 0.
      repeats = step == 0 ? repeats + 1 : 0;
      if (repeats == (num_durations == 0 ? 3 : 5)) {
        step = 1;
        repeats = 0;
      }
      t += step;
    }
    if (!r.tokens.empty()) {
      r.tokens.erase(r.tokens.begin(), r.tokens.begin() + context_size);
    }
  }
  return results;
}

std::vector<OfflineTransducerDecoderResult>
OfflineTransducerGreedySearchDecoder::Decode(Ort::Value encoder_out,
                                             Ort::Value encoder_out_length,
                                             OfflineStream **ss /*= nullptr*/,
                                             int32_t n /*= 0*/) {
  if (model_->RequiresGreedySearch()) {
    return DecodeUnpacked(model_, &encoder_out, encoder_out_length, n,
                          blank_penalty_);
  }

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
