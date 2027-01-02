// sherpa-onnx/csrc/offline-transducer-greedy-search-decoder.cc
//
// Copyright (c)  2023  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-transducer-greedy-search-decoder.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iterator>
#include <utility>
#include <vector>

#include "Eigen/Dense"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/math.h"
#include "sherpa-onnx/csrc/offline-transducer-decoder-utils.h"
#include "sherpa-onnx/csrc/onnx-utils.h"
#include "sherpa-onnx/csrc/packed-sequence.h"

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

      int32_t token = MaxElementIndex(p, vocab_size);
      int32_t step = token == 0 ? 1 : 0;
      if (num_durations != 0) {
        // A blank chooses the best strictly positive duration.
        const auto *durations = p + vocab_size;
        step += MaxElementIndex(durations + step, num_durations - step);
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

  (void)ss;
  (void)n;

  auto encoder_out_shape = encoder_out.GetTensorTypeAndShapeInfo().GetShape();
  int32_t batch_size = static_cast<int32_t>(encoder_out_shape[0]);
  if (batch_size == 0) {
    return {};
  }

  int32_t encoder_dim = static_cast<int32_t>(encoder_out_shape[2]);
  int32_t vocab_size = model_->VocabSize();
  int32_t context_size = model_->ContextSize();
  if (vocab_size <= 0) {
    return std::vector<OfflineTransducerDecoderResult>(batch_size);
  }

  auto memory_info =
      Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);

  auto run_decoder = [this](Ort::Value decoder_input) {
    return model_->RunDecoder(std::move(decoder_input));
  };

  TransducerDecoderCache decoder_cache(context_size);

  if (batch_size == 1) {
    int64_t raw_frames = encoder_out_length.GetTensorData<int64_t>()[0];
    int32_t num_frames = static_cast<int32_t>(std::max<int64_t>(
        0, std::min<int64_t>(raw_frames, encoder_out_shape[1])));
    std::vector<OfflineTransducerDecoderResult> ans(1);
    if (num_frames <= 0) {
      return ans;
    }

    auto &r = ans[0];
    r.tokens.resize(context_size, -1);
    // 0 is the ID of the blank token
    r.tokens.back() = 0;

    std::vector<const int64_t *> contexts(1, r.tokens.data());
    std::vector<int32_t> ctx_ids;
    decoder_cache.Resolve(contexts, run_decoder, &ctx_ids);
    int32_t cur_ctx_id = ctx_ids[0];
    int32_t decoder_dim = decoder_cache.DecoderDim();

    float *enc_base = encoder_out.GetTensorMutableData<float>();
    std::array<int64_t, 2> enc_row_shape{1, encoder_dim};
    std::array<int64_t, 2> dec_row_shape{1, decoder_dim};

    for (int32_t t = 0; t != num_frames; ++t) {
      Ort::Value cur_encoder_out = Ort::Value::CreateTensor(
          memory_info, enc_base + static_cast<size_t>(t) * encoder_dim,
          encoder_dim, enc_row_shape.data(), enc_row_shape.size());

      const float *dec_row = decoder_cache.Row(cur_ctx_id);
      Ort::Value cur_decoder_out = Ort::Value::CreateTensor(
          memory_info, const_cast<float *>(dec_row), decoder_dim,
          dec_row_shape.data(), dec_row_shape.size());

      Ort::Value logit = model_->RunJoiner(std::move(cur_encoder_out),
                                           std::move(cur_decoder_out));
      float *p_logit = logit.GetTensorMutableData<float>();
      if (blank_penalty_ > 0.0f) {
        p_logit[0] -= blank_penalty_;  // assuming blank id is 0
      }

      Eigen::Map<const Eigen::ArrayXf> vec(p_logit, vocab_size);
      Eigen::Index max_idx = 0;
      float max_val = vec.maxCoeff(&max_idx);
      auto y = static_cast<int32_t>(max_idx);

      // blank id is hardcoded to 0; also treat unk as blank
      if (y != 0 && y != unk_id_) {
        float sum = (vec - max_val).exp().sum();
        float log_prob = -std::log(sum);

        r.tokens.push_back(y);
        r.timestamps.push_back(t);
        r.ys_log_probs.push_back(log_prob);

        contexts[0] = r.tokens.data() + r.tokens.size() - context_size;
        decoder_cache.Resolve(contexts, run_decoder, &ctx_ids);
        cur_ctx_id = ctx_ids[0];
      }
    }

    r.tokens = {r.tokens.begin() + context_size, r.tokens.end()};
    return ans;
  }

  PackedSequence packed_encoder_out = PackPaddedSequence(
      model_->Allocator(), &encoder_out, &encoder_out_length);

  std::vector<OfflineTransducerDecoderResult> ans(batch_size);
  if (packed_encoder_out.batch_sizes.empty()) {
    return ans;
  }

  for (auto &r : ans) {
    r.tokens.resize(context_size, -1);
    // 0 is the ID of the blank token
    r.tokens.back() = 0;
  }

  int32_t initial_active = packed_encoder_out.batch_sizes[0];
  std::vector<const int64_t *> contexts(1, ans[0].tokens.data());
  std::vector<int32_t> ctx_ids;
  decoder_cache.Resolve(contexts, run_decoder, &ctx_ids);

  int32_t decoder_dim = decoder_cache.DecoderDim();
  std::vector<float> cur_decoder_buf(static_cast<size_t>(initial_active) *
                                     decoder_dim);
  const float *init_dec_row = decoder_cache.Row(ctx_ids[0]);
  for (int32_t i = 0; i != initial_active; ++i) {
    std::memcpy(cur_decoder_buf.data() + static_cast<size_t>(i) * decoder_dim,
                init_dec_row, sizeof(float) * decoder_dim);
  }

  std::vector<int32_t> emitted_indices;
  emitted_indices.reserve(initial_active);

  int32_t start = 0;
  int32_t t = 0;
  for (auto cur_n : packed_encoder_out.batch_sizes) {
    Ort::Value cur_encoder_out = packed_encoder_out.Get(start, cur_n);
    start += cur_n;

    std::array<int64_t, 2> dec_shape{cur_n, decoder_dim};
    Ort::Value cur_decoder_out = Ort::Value::CreateTensor(
        memory_info, cur_decoder_buf.data(),
        static_cast<size_t>(cur_n) * decoder_dim, dec_shape.data(),
        dec_shape.size());

    Ort::Value logit = model_->RunJoiner(std::move(cur_encoder_out),
                                         std::move(cur_decoder_out));
    float *p_logit = logit.GetTensorMutableData<float>();

    emitted_indices.clear();
    for (int32_t i = 0; i != cur_n; ++i, p_logit += vocab_size) {
      if (blank_penalty_ > 0.0f) {
        p_logit[0] -= blank_penalty_;  // assuming blank id is 0
      }

      Eigen::Map<const Eigen::ArrayXf> vec(p_logit, vocab_size);
      Eigen::Index max_idx = 0;
      float max_val = vec.maxCoeff(&max_idx);
      auto y = static_cast<int32_t>(max_idx);

      // blank id is hardcoded to 0; also treat unk as blank
      if (y != 0 && y != unk_id_) {
        float sum = (vec - max_val).exp().sum();
        float log_prob = -std::log(sum);

        ans[i].tokens.push_back(y);
        ans[i].timestamps.push_back(t);
        ans[i].ys_log_probs.push_back(log_prob);
        emitted_indices.push_back(i);
      }
    }

    if (!emitted_indices.empty()) {
      contexts.clear();
      contexts.reserve(emitted_indices.size());
      for (int32_t idx : emitted_indices) {
        const auto &toks = ans[idx].tokens;
        contexts.push_back(toks.data() + toks.size() - context_size);
      }

      decoder_cache.Resolve(contexts, run_decoder, &ctx_ids);
      for (size_t k = 0; k < emitted_indices.size(); ++k) {
        int32_t idx = emitted_indices[k];
        std::memcpy(
            cur_decoder_buf.data() + static_cast<size_t>(idx) * decoder_dim,
            decoder_cache.Row(ctx_ids[k]), sizeof(float) * decoder_dim);
      }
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
