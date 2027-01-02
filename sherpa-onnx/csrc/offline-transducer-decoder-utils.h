// sherpa-onnx/csrc/offline-transducer-decoder-utils.h
//
// Copyright (c)  2026  Xiaomi Corporation

#ifndef SHERPA_ONNX_CSRC_OFFLINE_TRANSDUCER_DECODER_UTILS_H_
#define SHERPA_ONNX_CSRC_OFFLINE_TRANSDUCER_DECODER_UTILS_H_

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <unordered_map>
#include <utility>
#include <vector>

#include "onnxruntime_cxx_api.h"  // NOLINT
#include "sherpa-onnx/csrc/hypothesis.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/math.h"

namespace sherpa_onnx {

// Fixed-capacity inline key for stateless transducer decoder contexts.
// Avoids heap allocations for the common context_size <= 4 case while
// supporting arbitrary context sizes via fallback storage.
struct TransducerContextKey {
  static constexpr int32_t kInlineCapacity = 4;

  int32_t size = 0;

  std::array<int64_t, kInlineCapacity> inline_tokens{};

  std::vector<int64_t> extra_tokens;

  void Assign(const int64_t *tokens, int32_t n) {
    size = n;
    if (n <= kInlineCapacity) {
      extra_tokens.clear();
      for (int32_t i = 0; i < n; ++i) {
        inline_tokens[i] = tokens[i];
      }
    } else {
      extra_tokens.assign(tokens, tokens + n);
    }
  }

  const int64_t *Data() const {
    return size <= kInlineCapacity ? inline_tokens.data() : extra_tokens.data();
  }

  bool operator==(const TransducerContextKey &other) const {
    if (size != other.size) {
      return false;
    }

    const int64_t *a = Data();
    const int64_t *b = other.Data();
    for (int32_t i = 0; i < size; ++i) {
      if (a[i] != b[i]) {
        return false;
      }
    }

    return true;
  }
};

struct TransducerContextKeyHash {
  size_t operator()(const TransducerContextKey &key) const {
    size_t h = static_cast<size_t>(key.size);
    const int64_t *p = key.Data();
    std::hash<int64_t> hasher;
    for (int32_t i = 0; i < key.size; ++i) {
      h ^= hasher(p[i]) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return h;
  }
};

// Per-Decode() cache for stateless transducer prediction networks.
// Stores decoder outputs keyed by the last `context_size` tokens so repeated
// contexts across frames and hypotheses are evaluated at most once.
class TransducerDecoderCache {
 public:
  explicit TransducerDecoderCache(int32_t context_size)
      : context_size_(context_size),
        memory_info_(Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator,
                                                OrtMemTypeDefault)) {}

  // Resolves each context pointer (length `context_size_`) to a cached row ID
  // in `*out_ids`. Unique cache misses are evaluated in a single batched
  // `run_decoder(Ort::Value)` call.
  template <typename RunDecoderFn>
  void Resolve(const std::vector<const int64_t *> &contexts,
               RunDecoderFn &&run_decoder, std::vector<int32_t> *out_ids) {
    out_ids->resize(contexts.size());
    miss_inputs_.clear();
    int32_t num_misses = 0;

    for (size_t i = 0; i < contexts.size(); ++i) {
      scratch_key_.Assign(contexts[i], context_size_);
      auto it = cache_map_.find(scratch_key_);
      if (it != cache_map_.end()) {
        (*out_ids)[i] = it->second;
      } else {
        int32_t new_id = static_cast<int32_t>(cache_map_.size());
        cache_map_.emplace(scratch_key_, new_id);
        (*out_ids)[i] = new_id;
        miss_inputs_.insert(miss_inputs_.end(), contexts[i],
                            contexts[i] + context_size_);
        ++num_misses;
      }
    }

    if (num_misses == 0) {
      return;
    }

    std::array<int64_t, 2> shape{num_misses, context_size_};
    Ort::Value decoder_input = Ort::Value::CreateTensor(
        memory_info_, miss_inputs_.data(), miss_inputs_.size(), shape.data(),
        shape.size());

    Ort::Value decoder_out = run_decoder(std::move(decoder_input));
    auto out_shape = decoder_out.GetTensorTypeAndShapeInfo().GetShape();
    if (out_shape.size() != 2 || out_shape[0] != num_misses) {
      SHERPA_ONNX_LOGE(
          "Expected 2-D decoder output with batch size %d, got rank %d and "
          "dim0 %d",
          num_misses, static_cast<int32_t>(out_shape.size()),
          out_shape.empty() ? -1 : static_cast<int32_t>(out_shape[0]));
      SHERPA_ONNX_EXIT(-1);
    }

    int32_t out_dim = static_cast<int32_t>(out_shape[1]);
    if (decoder_dim_ == 0) {
      decoder_dim_ = out_dim;
    } else if (decoder_dim_ != out_dim) {
      SHERPA_ONNX_LOGE("Inconsistent decoder output dim: expected %d, got %d",
                       decoder_dim_, out_dim);
      SHERPA_ONNX_EXIT(-1);
    }

    const float *src = decoder_out.GetTensorData<float>();
    size_t count = static_cast<size_t>(num_misses) * decoder_dim_;
    cache_data_.insert(cache_data_.end(), src, src + count);
  }

  int32_t DecoderDim() const { return decoder_dim_; }

  int32_t NumCached() const { return static_cast<int32_t>(cache_map_.size()); }

  const float *Row(int32_t id) const {
    return cache_data_.data() + static_cast<size_t>(id) * decoder_dim_;
  }

 private:
  int32_t context_size_ = 0;

  int32_t decoder_dim_ = 0;

  Ort::MemoryInfo memory_info_;

  std::unordered_map<TransducerContextKey, int32_t, TransducerContextKeyHash>
      cache_map_;

  std::vector<float> cache_data_;

  std::vector<int64_t> miss_inputs_;

  TransducerContextKey scratch_key_;
};

// Deduplicates hypotheses within each utterance of a frame that share the same
// decoder context ID. Hypotheses with the same (utterance, context_id) produce
// identical joiner inputs and logits.
inline int32_t DeduplicateFrameJoinerRows(
    int32_t num_utterances, const std::vector<int32_t> &hyps_row_splits,
    const std::vector<int32_t> &prev_ctx_ids,
    std::vector<int32_t> *hyp_to_unique_row,
    std::vector<int32_t> *unique_utt_ids,
    std::vector<int32_t> *unique_ctx_ids) {
  int32_t num_hyps = hyps_row_splits.empty() ? 0 : hyps_row_splits.back();
  hyp_to_unique_row->resize(num_hyps);
  unique_utt_ids->clear();
  unique_ctx_ids->clear();

  int32_t num_unique = 0;
  for (int32_t u = 0; u < num_utterances; ++u) {
    int32_t start = hyps_row_splits[u];
    int32_t end = hyps_row_splits[u + 1];
    for (int32_t i = start; i < end; ++i) {
      int32_t ctx_id = prev_ctx_ids[i];
      int32_t found_row = -1;
      for (int32_t j = start; j < i; ++j) {
        if (prev_ctx_ids[j] == ctx_id) {
          found_row = (*hyp_to_unique_row)[j];
          break;
        }
      }

      if (found_row >= 0) {
        (*hyp_to_unique_row)[i] = found_row;
      } else {
        (*hyp_to_unique_row)[i] = num_unique;
        unique_utt_ids->push_back(u);
        unique_ctx_ids->push_back(ctx_id);
        ++num_unique;
      }
    }
  }

  return num_unique;
}

struct TokenScore {
  float value = 0.0f;

  int32_t index = 0;
};

// Extracts top-k (value, index) pairs from `row[0..vocab_size)` into `*out`
// in descending value order (smaller index wins ties), reusing `*out` storage.
inline void SelectRowTopK(const float *row, int32_t vocab_size, int32_t topk,
                          std::vector<TokenScore> *out) {
  out->clear();
  int32_t k_num = std::max<int32_t>(0, std::min<int32_t>(vocab_size, topk));
  if (k_num == 0) {
    return;
  }

  constexpr int32_t kSmallTopkThreshold = 32;
  if (k_num <= kSmallTopkThreshold) {
    std::array<TokenScore, kSmallTopkThreshold> top;
    int32_t count = 0;
    for (int32_t i = 0; i < k_num; ++i) {
      float val = row[i];
      int32_t pos = count;
      while (pos > 0 && val > top[pos - 1].value) {
        top[pos] = top[pos - 1];
        --pos;
      }
      top[pos] = {val, i};
      ++count;
    }

    float min_val = top[k_num - 1].value;
    for (int32_t i = k_num; i < vocab_size; ++i) {
      float val = row[i];
      if (val > min_val) {
        int32_t pos = k_num - 1;
        while (pos > 0 && val > top[pos - 1].value) {
          top[pos] = top[pos - 1];
          --pos;
        }
        top[pos] = {val, i};
        min_val = top[k_num - 1].value;
      }
    }

    out->assign(top.begin(), top.begin() + k_num);
    return;
  }

  std::vector<int32_t> indices = TopkIndex(row, vocab_size, k_num);
  out->reserve(indices.size());
  for (int32_t idx : indices) {
    out->push_back({row[idx], idx});
  }
}

struct TokenSequenceHash {
  size_t operator()(const std::vector<int64_t> &ys) const {
    size_t h = ys.size();
    std::hash<int64_t> hasher;
    for (int64_t t : ys) {
      h ^= hasher(t) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return h;
  }
};

// Merges `hyp` into `hyps` using the same semantics as Hypotheses::Add():
// if a hypothesis with an identical token sequence `ys` already exists,
// combine their log probabilities via LogAdd<double> while keeping the first
// hypothesis's metadata.
inline void AddOrMergeHypothesis(
    Hypothesis hyp, std::vector<Hypothesis> *hyps,
    std::unordered_map<std::vector<int64_t>, size_t, TokenSequenceHash>
        *large_beam_index = nullptr) {
  constexpr size_t kLinearMergeLimit = 32;
  if (large_beam_index == nullptr || hyps->size() < kLinearMergeLimit) {
    for (auto &existing : *hyps) {
      if (existing.ys.size() == hyp.ys.size() && existing.ys == hyp.ys) {
        existing.log_prob = LogAdd<double>()(existing.log_prob, hyp.log_prob);
        return;
      }
    }

    if (large_beam_index != nullptr && hyps->size() + 1 == kLinearMergeLimit) {
      large_beam_index->clear();
      large_beam_index->reserve(kLinearMergeLimit * 2);
      for (size_t i = 0; i < hyps->size(); ++i) {
        large_beam_index->emplace((*hyps)[i].ys, i);
      }
      large_beam_index->emplace(hyp.ys, hyps->size());
    }

    hyps->push_back(std::move(hyp));
    return;
  }

  auto it = large_beam_index->find(hyp.ys);
  if (it != large_beam_index->end()) {
    (*hyps)[it->second].log_prob =
        LogAdd<double>()((*hyps)[it->second].log_prob, hyp.log_prob);
  } else {
    size_t idx = hyps->size();
    large_beam_index->emplace(hyp.ys, idx);
    hyps->push_back(std::move(hyp));
  }
}

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_TRANSDUCER_DECODER_UTILS_H_
