// sherpa-onnx/csrc/offline-transducer-modified-beam-search-decoder.cc
//
// Copyright (c)  2023  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-transducer-modified-beam-search-decoder.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <deque>
#include <unordered_map>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/context-graph.h"
#include "sherpa-onnx/csrc/hypothesis.h"
#include "sherpa-onnx/csrc/log.h"
#include "sherpa-onnx/csrc/math.h"
#include "sherpa-onnx/csrc/offline-transducer-decoder-utils.h"
#include "sherpa-onnx/csrc/onnx-utils.h"
#include "sherpa-onnx/csrc/packed-sequence.h"

namespace sherpa_onnx {

namespace {

struct BeamCandidate {
  float score = 0.0f;

  float token_log_prob = 0.0f;

  int32_t hyp_index = 0;

  int32_t token_id = 0;
};

Hypothesis SelectMostProbable(const std::vector<Hypothesis> &hyps) {
  return *std::max_element(
      hyps.begin(), hyps.end(), [](const Hypothesis &a, const Hypothesis &b) {
        return a.TotalLogProb() / a.ys.size() < b.TotalLogProb() / b.ys.size();
      });
}

}  // namespace

std::vector<OfflineTransducerDecoderResult>
OfflineTransducerModifiedBeamSearchDecoder::Decode(
    Ort::Value encoder_out, Ort::Value encoder_out_length,
    OfflineStream **ss /*=nullptr */, int32_t n /*= 0*/) {
  auto encoder_out_shape = encoder_out.GetTensorTypeAndShapeInfo().GetShape();
  int32_t batch_size = static_cast<int32_t>(encoder_out_shape[0]);

  if (ss != nullptr) {
    SHERPA_ONNX_CHECK_EQ(batch_size, n);
  }
  (void)n;

  if (batch_size == 0) {
    return {};
  }

  int32_t encoder_dim = static_cast<int32_t>(encoder_out_shape[2]);
  int32_t vocab_size = model_->VocabSize();
  int32_t context_size = model_->ContextSize();
  if (vocab_size <= 0) {
    return std::vector<OfflineTransducerDecoderResult>(batch_size);
  }

  PackedSequence packed_encoder_out;
  std::vector<int32_t> sorted_indexes;
  std::vector<int32_t> batch_sizes;
  const float *encoder_data = nullptr;

  if (batch_size == 1) {
    int64_t raw_frames = encoder_out_length.GetTensorData<int64_t>()[0];
    int32_t num_frames = static_cast<int32_t>(std::max<int64_t>(
        0, std::min<int64_t>(raw_frames, encoder_out_shape[1])));
    sorted_indexes = {0};
    if (num_frames > 0) {
      batch_sizes.assign(num_frames, 1);
    }
    encoder_data = encoder_out.GetTensorData<float>();
  } else {
    packed_encoder_out = PackPaddedSequence(model_->Allocator(), &encoder_out,
                                            &encoder_out_length);
    sorted_indexes = std::move(packed_encoder_out.sorted_indexes);
    batch_sizes = std::move(packed_encoder_out.batch_sizes);
    encoder_data = packed_encoder_out.data.GetTensorData<float>();
  }

  std::vector<int64_t> blanks(context_size, -1);
  blanks.back() = 0;

  std::deque<std::vector<Hypothesis>> finalized;
  std::vector<std::vector<Hypothesis>> cur;
  cur.reserve(batch_size);
  std::vector<Hypothesis> prev;

  std::vector<ContextGraphPtr> context_graphs(batch_size, nullptr);

  for (int32_t i = 0; i < batch_size; ++i) {
    const ContextState *context_state = nullptr;
    if (ss != nullptr) {
      context_graphs[i] = ss[sorted_indexes[i]]->GetContextGraph();
      if (context_graphs[i] != nullptr) {
        context_state = context_graphs[i]->Root();
      }
    }

    std::vector<Hypothesis> blank_hyps;
    blank_hyps.emplace_back(blanks, 0, context_state);
    cur.push_back(std::move(blank_hyps));
  }

  auto memory_info =
      Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);

  auto run_decoder = [this](Ort::Value decoder_input) {
    return model_->RunDecoder(std::move(decoder_input));
  };

  TransducerDecoderCache decoder_cache(context_size);

  std::vector<int32_t> hyps_row_splits;
  std::vector<const int64_t *> contexts;
  std::vector<int32_t> prev_ctx_ids;
  std::vector<int32_t> hyp_to_unique_row;
  std::vector<int32_t> unique_utt_ids;
  std::vector<int32_t> unique_ctx_ids;
  std::vector<float> unique_enc_buf;
  std::vector<float> unique_dec_buf;
  std::vector<float> row_lse;
  std::vector<std::vector<TokenScore>> row_topk;
  std::vector<BeamCandidate> candidates;
  std::unordered_map<std::vector<int64_t>, size_t, TokenSequenceHash>
      large_beam_index;

  int32_t start = 0;
  int32_t t = 0;
  for (auto cur_n : batch_sizes) {
    const float *cur_encoder_data =
        encoder_data + static_cast<size_t>(start) * encoder_dim;
    start += cur_n;

    if (cur_n < static_cast<int32_t>(cur.size())) {
      for (int32_t k = static_cast<int32_t>(cur.size()) - 1; k >= cur_n; --k) {
        finalized.push_front(std::move(cur[k]));
      }

      cur.erase(cur.begin() + cur_n, cur.end());
    }  // if (cur_n < static_cast<int32_t>(cur.size()))

    // Due to merging paths with identical token sequences,
    // not all utterances have "max_active_paths" paths.
    hyps_row_splits.clear();
    hyps_row_splits.reserve(cur.size() + 1);
    hyps_row_splits.push_back(0);
    int32_t num_hyps = 0;
    for (const auto &hyps : cur) {
      num_hyps += static_cast<int32_t>(hyps.size());
      hyps_row_splits.push_back(num_hyps);
    }

    prev.clear();
    prev.reserve(num_hyps);
    for (auto &hyps : cur) {
      for (auto &h : hyps) {
        prev.push_back(std::move(h));
      }
    }
    cur.clear();
    cur.reserve(cur_n);

    if (num_hyps == 0) {
      cur.resize(cur_n);
      ++t;
      continue;
    }

    contexts.resize(num_hyps);
    for (int32_t i = 0; i < num_hyps; ++i) {
      const auto &ys = prev[i].ys;
      contexts[i] = ys.data() + ys.size() - context_size;
    }

    decoder_cache.Resolve(contexts, run_decoder, &prev_ctx_ids);
    int32_t decoder_dim = decoder_cache.DecoderDim();

    int32_t num_unique = DeduplicateFrameJoinerRows(
        cur_n, hyps_row_splits, prev_ctx_ids, &hyp_to_unique_row,
        &unique_utt_ids, &unique_ctx_ids);

    unique_enc_buf.resize(static_cast<size_t>(num_unique) * encoder_dim);
    unique_dec_buf.resize(static_cast<size_t>(num_unique) * decoder_dim);
    for (int32_t r = 0; r < num_unique; ++r) {
      const float *enc_src = cur_encoder_data +
                             static_cast<size_t>(unique_utt_ids[r]) *
                                 encoder_dim;
      const float *dec_src = decoder_cache.Row(unique_ctx_ids[r]);
      std::memcpy(unique_enc_buf.data() + static_cast<size_t>(r) * encoder_dim,
                  enc_src, sizeof(float) * encoder_dim);
      std::memcpy(unique_dec_buf.data() + static_cast<size_t>(r) * decoder_dim,
                  dec_src, sizeof(float) * decoder_dim);
    }

    std::array<int64_t, 2> enc_shape{num_unique, encoder_dim};
    std::array<int64_t, 2> dec_shape{num_unique, decoder_dim};
    Ort::Value joiner_enc = Ort::Value::CreateTensor(
        memory_info, unique_enc_buf.data(), unique_enc_buf.size(),
        enc_shape.data(), enc_shape.size());
    Ort::Value joiner_dec = Ort::Value::CreateTensor(
        memory_info, unique_dec_buf.data(), unique_dec_buf.size(),
        dec_shape.data(), dec_shape.size());

    Ort::Value logit =
        model_->RunJoiner(std::move(joiner_enc), std::move(joiner_dec));

    float *p_logit = logit.GetTensorMutableData<float>();
    if (blank_penalty_ > 0.0f) {
      // assuming blank id is 0
      SubtractBlank(p_logit, vocab_size, num_unique, 0, blank_penalty_);
    }

    row_lse.resize(num_unique);
    if (static_cast<int32_t>(row_topk.size()) < num_unique) {
      row_topk.resize(num_unique);
    }

    for (int32_t r = 0; r < num_unique; ++r) {
      const float *row = p_logit + static_cast<size_t>(r) * vocab_size;
      row_lse[r] = LogSumExp(row, vocab_size);
      SelectRowTopK(row, vocab_size, max_active_paths_, &row_topk[r]);
    }

    // Merge per-row top-k candidates for each utterance
    for (int32_t i = 0; i != cur_n; ++i) {
      int32_t row_start = hyps_row_splits[i];
      int32_t row_end = hyps_row_splits[i + 1];

      candidates.clear();
      int32_t per_hyp_candidates = std::max<int32_t>(
          0, std::min<int32_t>(vocab_size, max_active_paths_));
      candidates.reserve(static_cast<size_t>(row_end - row_start) *
                         per_hyp_candidates);

      for (int32_t hyp_idx = row_start; hyp_idx < row_end; ++hyp_idx) {
        int32_t uniq_row = hyp_to_unique_row[hyp_idx];
        float lse = row_lse[uniq_row];
        float base_log_prob = static_cast<float>(prev[hyp_idx].log_prob);
        for (const auto &entry : row_topk[uniq_row]) {
          float token_log_prob = entry.value - lse;
          candidates.push_back(
              {token_log_prob + base_log_prob, token_log_prob, hyp_idx,
               entry.index});
        }
      }

      int32_t k_sel = std::max<int32_t>(
          0, std::min<int32_t>(static_cast<int32_t>(candidates.size()),
                               max_active_paths_));

      std::partial_sort(
          candidates.begin(), candidates.begin() + k_sel, candidates.end(),
          [](const BeamCandidate &a, const BeamCandidate &b) {
            if (a.score != b.score) {
              return a.score > b.score;
            }
            if (a.hyp_index != b.hyp_index) {
              return a.hyp_index < b.hyp_index;
            }
            return a.token_id < b.token_id;
          });

      std::vector<Hypothesis> next_hyps;
      next_hyps.reserve(k_sel);
      large_beam_index.clear();

      for (int32_t ci = 0; ci < k_sel; ++ci) {
        const auto &cand = candidates[ci];
        Hypothesis new_hyp = prev[cand.hyp_index];

        float context_score = 0.0f;
        const ContextState *context_state = new_hyp.context_state;
        // blank is hardcoded to 0; also treat unk as blank
        if (cand.token_id != 0 && cand.token_id != unk_id_) {
          new_hyp.ys.push_back(cand.token_id);
          new_hyp.timestamps.push_back(t);
          new_hyp.ys_probs.push_back(cand.token_log_prob);

          if (context_graphs[i] != nullptr) {
            auto context_res = context_graphs[i]->ForwardOneStep(
                context_state, cand.token_id, false /* non-strict mode */);
            context_score = std::get<0>(context_res);
            new_hyp.context_state = std::get<1>(context_res);
          }
        }

        new_hyp.log_prob = cand.score + context_score;
        AddOrMergeHypothesis(std::move(new_hyp), &next_hyps,
                             &large_beam_index);
      }

      cur.push_back(std::move(next_hyps));
    }  // for (int32_t i = 0; i != cur_n; ++i)

    ++t;
  }  // for (auto cur_n : batch_sizes)

  for (auto &h : finalized) {
    cur.push_back(std::move(h));
  }

  // Finalize context biasing matching
  for (size_t i = 0; i < cur.size(); ++i) {
    if (context_graphs[i] != nullptr) {
      for (auto &hyp : cur[i]) {
        auto context_res = context_graphs[i]->Finalize(hyp.context_state);
        hyp.log_prob += context_res.first;
        hyp.context_state = context_res.second;
      }
    }
  }

  std::vector<OfflineTransducerDecoderResult> unsorted_ans(batch_size);
  if (lm_ != nullptr) {
    std::vector<Hypotheses> cur_hyps;
    cur_hyps.reserve(batch_size);
    for (auto &hyps : cur) {
      cur_hyps.emplace_back(std::move(hyps));
    }

    // use LM for rescoring
    lm_->ComputeLMScore(lm_scale_, context_size, &cur_hyps);

    for (int32_t i = 0; i != batch_size; ++i) {
      if (cur_hyps[i].Size() == 0) {
        continue;
      }

      Hypothesis hyp = cur_hyps[i].GetMostProbable(true);
      auto &r = unsorted_ans[sorted_indexes[i]];

      // strip leading blanks
      r.tokens = {hyp.ys.begin() + context_size, hyp.ys.end()};
      r.timestamps = std::move(hyp.timestamps);
      r.ys_log_probs = std::move(hyp.ys_probs);
    }
  } else {
    for (int32_t i = 0; i != batch_size; ++i) {
      if (cur[i].empty()) {
        continue;
      }

      Hypothesis hyp = SelectMostProbable(cur[i]);
      auto &r = unsorted_ans[sorted_indexes[i]];

      // strip leading blanks
      r.tokens = {hyp.ys.begin() + context_size, hyp.ys.end()};
      r.timestamps = std::move(hyp.timestamps);
      r.ys_log_probs = std::move(hyp.ys_probs);
    }
  }

  return unsorted_ans;
}

}  // namespace sherpa_onnx
