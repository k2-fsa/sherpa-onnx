// sherpa-onnx/csrc/offline-recognizer-qwen3-asr-impl.cc
//
// Copyright (c)  2026 zengyw

#include "sherpa-onnx/csrc/offline-recognizer-qwen3-asr-impl.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#if __ANDROID_API__ >= 9
#include "android/asset_manager.h"
#include "android/asset_manager_jni.h"
#endif

#if __OHOS__
#include "rawfile/raw_file_manager.h"
#endif

#include "onnxruntime_cxx_api.h"  // NOLINT
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/math.h"
#include "sherpa-onnx/csrc/onnx-utils.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

namespace {

// Mel-frame chunk length (in frames) assumed by the Qwen3-ASR conv frontend
// when mapping log-mel features to audio tokens. Must match the chunk size
// baked into the exported ONNX graph; used by FeatToAudioTokensLen() to size
// the encoder mask.
constexpr int32_t kQwen3ChunkSize = 100;
// Number of mel bins per frame for Qwen3-ASR (Whisper-style log-mel). Must
// match the feature extractor (`WhisperTag` dim), `NormalizeWhisperFeatures`
// row width, and the last dimension of the conv-frontend ONNX input.
constexpr int32_t kQwen3MelDim = 128;

// Qwen3-ASR hotwords are placed in the system-role segment of the chat template
constexpr char kQwen3SystemPromptPrefix[] = "<|im_start|>system\n";
constexpr char kQwen3SystemPromptSuffix[] =
    "<|im_end|>\n<|im_start|>user\n<|audio_start|>";  // NOLINT

// Format hotwords for the Qwen3 chat template: ASCII comma-separated list
// (e.g. "foo,bar,baz");
static std::string Qwen3FormatHotwordsForPrompt(const std::string &csv) {
  const std::vector<std::string> parts = SplitStringAndTrim(csv, ',');
  return Join(parts, " ");
}

static void Qwen3LogMaxTotalLenSuggestions(int32_t max_seq_len,
                                           int32_t model_max_len) {
  SHERPA_ONNX_LOGE(
      "The max_total_len (%d) caps prompt + audio KV (model limit %d). "
      "Suggestions:",
      max_seq_len, model_max_len);
  SHERPA_ONNX_LOGE(
      "  1) Reduce hotwords: fewer or shorter hotwords shorten the prompt.");
  SHERPA_ONNX_LOGE(
      "  2) Shorten audio: shorter clips yield fewer audio_token_len.");
  SHERPA_ONNX_LOGE(
      "  3) Re-export the Qwen3-ASR decoder ONNX with a larger max_total_len, "
      "raise --qwen3-asr-max-total-len (up to the model limit), and/or "
      "increase --qwen3-asr-max-new-tokens if generation is truncated.");
}

int32_t FeatToAudioTokensLen(int32_t feat_len, int32_t chunk_size) {
  if (feat_len <= 0 || chunk_size <= 0) {
    return 0;
  }

  auto conv_out_len_3x_stride2 = [](int32_t n) -> int32_t {
    int32_t x = (n + 1) / 2;
    x = (x + 1) / 2;
    return (x + 1) / 2;
  };

  auto aftercnn = [](int32_t x) -> int32_t {
    if (x <= 0) {
      return 0;
    }
    x = (x - 1) / 2 + 1;
    x = (x - 1) / 2 + 1;
    return (x - 1) / 2 + 1;
  };

  const int32_t cs = chunk_size;
  const int32_t full = feat_len / cs;
  const int32_t rem = feat_len % cs;
  const int32_t tn = conv_out_len_3x_stride2(cs);

  int32_t out = full * tn;
  if (rem > 0) {
    out += aftercnn(rem);
  }

  return std::max(out, 0);
}

inline bool IsFloatOrHalfBitsTensorType(ONNXTensorElementDataType elem_type) {
  return elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
         elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 ||
         elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16;
}

inline float ReadFloatOrHalfBitsValue(const float *data_f32,
                                      const uint16_t *data_f16_bits,
                                      ONNXTensorElementDataType elem_type,
                                      int64_t index) {
  if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    return data_f32[index];
  }

  return HalfBitsToFloat(data_f16_bits[index]);
}

}  // namespace

std::string BuildQwen3SystemPromptText(
    const std::string &hotwords, const std::string &default_control_tokens) {
  if (default_control_tokens.empty()) {
    return hotwords;
  }

  if (hotwords.find("<digits>") != std::string::npos ||
      hotwords.find("<nodigits>") != std::string::npos) {
    return hotwords;
  }

  return default_control_tokens + hotwords;
}

int32_t Qwen3PlanAudioTruncation(int32_t before_len, int32_t audio_token_len,
                                 int32_t one_audio_len, int32_t after_len,
                                 int32_t max_seq_len, int32_t max_new_tokens) {
  if (one_audio_len <= 0 || max_seq_len <= 0) {
    return 0;
  }

  before_len = std::max<int32_t>(0, before_len);
  audio_token_len = std::max<int32_t>(0, audio_token_len);
  after_len = std::max<int32_t>(0, after_len);

  const int32_t available = max_seq_len - before_len - after_len;
  if (available < 0) {
    return -1;
  }
  if (available < one_audio_len) {
    return 0;
  }

  const int64_t context_len =
      static_cast<int64_t>(before_len) +
      static_cast<int64_t>(audio_token_len) * one_audio_len +
      static_cast<int64_t>(after_len);
  const int32_t max_decode_kv = std::max<int32_t>(0, max_new_tokens - 1);

  if (context_len < max_seq_len ||
      (context_len == max_seq_len && max_decode_kv == 0)) {
    return audio_token_len;
  }

  const int32_t reserve_kv =
      std::min<int32_t>(max_decode_kv, std::max<int32_t>(1, available / 4));
  const int32_t max_fit = available / one_audio_len;
  const int32_t target = std::max<int32_t>(1, (available - reserve_kv) /
                                                  one_audio_len);
  return std::min<int32_t>(audio_token_len, std::min<int32_t>(target, max_fit));
}

int64_t Qwen3SampleTokenWithTemperatureAndTopP(
    const void *logits, bool is_fp16, int32_t vocab_size, float temperature,
    float top_p, std::mt19937 *rng, std::mutex *rng_mutex, int64_t avoid_id) {
  if (!logits || vocab_size <= 0) {
    return 0;
  }

  auto greedy = [&]() -> int64_t {
    int32_t best = 0;
    float best_val = -std::numeric_limits<float>::infinity();
    bool found_valid = false;

    if (is_fp16) {
      const uint16_t *p = reinterpret_cast<const uint16_t *>(logits);
      for (int32_t i = 0; i < vocab_size; ++i) {
        if (avoid_id >= 0 && i == avoid_id) {
          continue;
        }
        float v = HalfBitsToFloat(p[i]);
        if (std::isfinite(v) && v > best_val) {
          best_val = v;
          best = i;
          found_valid = true;
        }
      }
    } else {
      const float *p = reinterpret_cast<const float *>(logits);
      for (int32_t i = 0; i < vocab_size; ++i) {
        if (avoid_id >= 0 && i == avoid_id) {
          continue;
        }
        float v = p[i];
        if (std::isfinite(v) && v > best_val) {
          best_val = v;
          best = i;
          found_valid = true;
        }
      }
    }

    return found_valid ? best : 0;
  };

  if (!std::isfinite(temperature) || temperature <= 1e-6f ||
      !std::isfinite(top_p) || top_p <= 0.0f || !rng) {
    return greedy();
  }

  thread_local std::vector<float> probs;
  probs.resize(static_cast<size_t>(vocab_size));

  float max_logit = -std::numeric_limits<float>::infinity();
  if (is_fp16) {
    const uint16_t *p = reinterpret_cast<const uint16_t *>(logits);
    for (int32_t i = 0; i < vocab_size; ++i) {
      if (avoid_id >= 0 && i == avoid_id) {
        probs[static_cast<size_t>(i)] =
            -std::numeric_limits<float>::infinity();
        continue;
      }
      float v = HalfBitsToFloat(p[i]);
      if (!std::isfinite(v)) {
        probs[static_cast<size_t>(i)] =
            -std::numeric_limits<float>::infinity();
        continue;
      }
      float scaled = v / temperature;
      probs[static_cast<size_t>(i)] = scaled;
      if (scaled > max_logit) {
        max_logit = scaled;
      }
    }
  } else {
    const float *p = reinterpret_cast<const float *>(logits);
    for (int32_t i = 0; i < vocab_size; ++i) {
      if (avoid_id >= 0 && i == avoid_id) {
        probs[static_cast<size_t>(i)] =
            -std::numeric_limits<float>::infinity();
        continue;
      }
      float v = p[i];
      if (!std::isfinite(v)) {
        probs[static_cast<size_t>(i)] =
            -std::numeric_limits<float>::infinity();
        continue;
      }
      float scaled = v / temperature;
      probs[static_cast<size_t>(i)] = scaled;
      if (scaled > max_logit) {
        max_logit = scaled;
      }
    }
  }

  if (!std::isfinite(max_logit)) {
    return greedy();
  }

  float sum = 0.0f;
  for (int32_t i = 0; i < vocab_size; ++i) {
    float v = probs[static_cast<size_t>(i)];
    if (!std::isfinite(v)) {
      probs[static_cast<size_t>(i)] = 0.0f;
      continue;
    }
    float e = std::exp(v - max_logit);
    probs[static_cast<size_t>(i)] = e;
    sum += e;
  }

  if (sum <= 0.0f || !std::isfinite(sum)) {
    return greedy();
  }

  auto draw_uniform = [&](float upper) -> float {
    std::uniform_real_distribution<float> dist(0.0f, upper);
    if (rng_mutex) {
      std::scoped_lock lock(*rng_mutex);
      return dist(*rng);
    }
    return dist(*rng);
  };

  if (top_p < 1.0f - 1e-6f) {
    thread_local std::vector<std::pair<int32_t, float>> cand;
    cand.clear();

    // Every token below (1 - top_p) * sum / vocab_size can contribute at most
    // (1 - top_p) * sum in total, so it cannot be needed for the exact top-p
    // nucleus. Use a 0.5x margin for float32 rounding and fall back to all
    // positive entries if rounding ever leaves cand_sum short.
    const float min_prob =
        0.5f * (1.0f - top_p) * sum / static_cast<float>(vocab_size);
    float cand_sum = 0.0f;
    for (int32_t i = 0; i < vocab_size; ++i) {
      float p = probs[static_cast<size_t>(i)];
      if (p > 0.0f && p >= min_prob) {
        cand.emplace_back(i, p);
        cand_sum += p;
      }
    }

    if (cand.empty() || cand_sum / sum < top_p) {
      cand.clear();
      for (int32_t i = 0; i < vocab_size; ++i) {
        float p = probs[static_cast<size_t>(i)];
        if (p > 0.0f) {
          cand.emplace_back(i, p);
        }
      }
    }

    if (cand.empty()) {
      return greedy();
    }

    const int32_t n = static_cast<int32_t>(cand.size());
    auto cmp = [](const std::pair<int32_t, float> &a,
                  const std::pair<int32_t, float> &b) {
      return a.second > b.second || (a.second == b.second && a.first < b.first);
    };

    int32_t sorted_prefix = 0;
    int32_t k = std::min<int32_t>(64, n);
    float cum_k = 0.0f;
    while (true) {
      if (k >= n || k >= 1024 || k > n / 8) {
        std::sort(cand.begin() + sorted_prefix, cand.end(), cmp);
        sorted_prefix = n;
        break;
      }
      std::partial_sort(cand.begin() + sorted_prefix, cand.begin() + k,
                        cand.end(), cmp);
      for (int32_t i = sorted_prefix; i < k; ++i) {
        cum_k += cand[static_cast<size_t>(i)].second;
      }
      sorted_prefix = k;
      if (cum_k / sum >= top_p) {
        break;
      }
      k = (k > n / 4) ? n : std::min<int32_t>(n, k * 4);
    }

    float kept_sum = 0.0f;
    int32_t cutoff = sorted_prefix;
    for (int32_t i = 0; i < sorted_prefix; ++i) {
      kept_sum += cand[static_cast<size_t>(i)].second;
      if (kept_sum / sum >= top_p) {
        cutoff = i + 1;
        break;
      }
    }

    if (cutoff <= 0 || kept_sum <= 0.0f) {
      return cand[0].first;
    }

    const float r = draw_uniform(kept_sum);
    float cumsum = 0.0f;
    for (int32_t i = 0; i < cutoff; ++i) {
      cumsum += cand[static_cast<size_t>(i)].second;
      if (r <= cumsum) {
        return cand[static_cast<size_t>(i)].first;
      }
    }

    return cand[static_cast<size_t>(cutoff - 1)].first;
  }

  const float r = draw_uniform(sum);
  float cumsum = 0.0f;
  int32_t last_nonzero = 0;
  for (int32_t i = 0; i < vocab_size; ++i) {
    const float p = probs[static_cast<size_t>(i)];
    if (p <= 0.0f) {
      continue;
    }
    last_nonzero = i;
    cumsum += p;
    if (r <= cumsum) {
      return i;
    }
  }

  return last_nonzero;
}

Ort::Value TrimAudioFeatures(Ort::Value audio_features, OrtAllocator *allocator,
                             bool *all_silent) {
  auto info = audio_features.GetTensorTypeAndShapeInfo();
  auto shape = info.GetShape();
  if (shape.size() != 3 || shape[0] != 1 || shape[1] <= 0 || shape[2] <= 0) {
    return audio_features;
  }

  auto elem_type =
      static_cast<ONNXTensorElementDataType>(info.GetElementType());
  if (!IsFloatOrHalfBitsTensorType(elem_type)) {
    return audio_features;
  }

  const int32_t A = static_cast<int32_t>(shape[1]);
  const int32_t H = static_cast<int32_t>(shape[2]);

  const float *data_f32 = nullptr;
  const uint16_t *data_f16_bits = nullptr;
  if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    data_f32 = audio_features.GetTensorData<float>();
  } else {
    data_f16_bits = audio_features.GetTensorData<uint16_t>();
  }

  int32_t A_valid = 0;
  const float eps = 1e-6f;

  for (int32_t a = A - 1; a >= 0; --a) {
    float max_energy = 0.0f;
    for (int32_t h = 0; h < H; ++h) {
      float v = ReadFloatOrHalfBitsValue(data_f32, data_f16_bits, elem_type,
                                         static_cast<int64_t>(a) * H + h);
      float abs_val = std::abs(v);
      if (abs_val > max_energy) {
        max_energy = abs_val;
      }
    }

    if (max_energy > eps) {
      A_valid = a + 1;
      break;
    }
  }

  if (A_valid <= 0) {
    // The whole clip is silence. Report it so the caller can short-circuit
    // before building any hotwords/language prompt tokens, instead of
    // silently falling through to decoding on an all-silence input.
    if (all_silent != nullptr) {
      *all_silent = true;
    }
    return audio_features;
  }

  if (A_valid == A) {
    return audio_features;
  }

  std::array<int64_t, 3> new_shape{1, static_cast<int64_t>(A_valid), H};
  Ort::Value trimmed = Ort::Value::CreateTensor(allocator, new_shape.data(),
                                                new_shape.size(), elem_type);

  if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    const float *src = audio_features.GetTensorData<float>();
    float *dst = trimmed.GetTensorMutableData<float>();
    std::memcpy(
        dst, src,
        static_cast<size_t>(A_valid) * static_cast<size_t>(H) * sizeof(float));
  } else {
    const uint16_t *src = audio_features.GetTensorData<uint16_t>();
    uint16_t *dst = trimmed.GetTensorMutableData<uint16_t>();
    std::memcpy(dst, src,
                static_cast<size_t>(A_valid) * static_cast<size_t>(H) *
                    sizeof(uint16_t));
  }

  return trimmed;
}

namespace {

Ort::Value TruncateAudioFeatures(Ort::Value audio_features, int32_t keep_frames,
                                 OrtAllocator *allocator) {
  if (keep_frames <= 0) {
    return audio_features;
  }

  auto info = audio_features.GetTensorTypeAndShapeInfo();
  auto shape = info.GetShape();
  if (shape.size() != 3 || shape[0] != 1 || shape[1] <= 0 || shape[2] <= 0) {
    return audio_features;
  }

  int32_t A = static_cast<int32_t>(shape[1]);
  int32_t H = static_cast<int32_t>(shape[2]);
  if (keep_frames >= A) {
    return audio_features;
  }

  auto elem_type =
      static_cast<ONNXTensorElementDataType>(info.GetElementType());
  if (elem_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
      elem_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 &&
      elem_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16) {
    return audio_features;
  }

  std::array<int64_t, 3> new_shape{1, static_cast<int64_t>(keep_frames), H};
  Ort::Value truncated = Ort::Value::CreateTensor(
      allocator, new_shape.data(), new_shape.size(),
      static_cast<ONNXTensorElementDataType>(elem_type));

  if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    const float *src = audio_features.GetTensorData<float>();
    float *dst = truncated.GetTensorMutableData<float>();
    std::memcpy(dst, src,
                static_cast<size_t>(keep_frames) * static_cast<size_t>(H) *
                    sizeof(float));
  } else {
    const uint16_t *src = audio_features.GetTensorData<uint16_t>();
    uint16_t *dst = truncated.GetTensorMutableData<uint16_t>();
    std::memcpy(dst, src,
                static_cast<size_t>(keep_frames) * static_cast<size_t>(H) *
                    sizeof(uint16_t));
  }

  return truncated;
}

Ort::Value BuildCachePosition(OrtAllocator *allocator, int32_t seq_len) {
  std::array<int64_t, 1> pos_shape{seq_len};
  Ort::Value cache_position = Ort::Value::CreateTensor<int64_t>(
      allocator, pos_shape.data(), pos_shape.size());

  int64_t *p = cache_position.GetTensorMutableData<int64_t>();
  std::iota(p, p + seq_len, int64_t{0});

  return cache_position;
}

inline float TensorAbsMax(const Ort::Value &t, int64_t limit) {
  auto info = t.GetTensorTypeAndShapeInfo();
  auto shape = info.GetShape();

  int64_t n = 1;
  for (auto d : shape) {
    if (d <= 0) {
      return 0.0f;
    }
    if (n > (std::numeric_limits<int64_t>::max() / d)) {
      return 0.0f;
    }
    n *= d;
  }

  if (limit > 0 && n > limit) {
    n = limit;
  }

  auto elem_type =
      static_cast<ONNXTensorElementDataType>(info.GetElementType());
  if (!IsFloatOrHalfBitsTensorType(elem_type)) {
    return 0.0f;
  }

  const float *data_f32 = nullptr;
  const uint16_t *data_f16_bits = nullptr;
  if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    data_f32 = t.GetTensorData<float>();
  } else {
    data_f16_bits = t.GetTensorData<uint16_t>();
  }

  float abs_max = 0.0f;
  for (int64_t i = 0; i < n; ++i) {
    float v = std::abs(
        ReadFloatOrHalfBitsValue(data_f32, data_f16_bits, elem_type, i));
    if (std::isfinite(v) && v > abs_max) {
      abs_max = v;
    }
  }

  return abs_max;
}

// Number of trailing tokens to inspect for degenerate repetition, and the
// maximum number of distinct token ids such a window may contain before the
// decode is treated as a repetition loop rather than speech. A degenerate
// greedy decode cycles over two or three token ids until max_new_tokens;
// real transcriptions -- even of repetitive lyrics -- vary more than that
// within 64 consecutive tokens.
constexpr int32_t kQwen3LoopWindow = 64;
constexpr int32_t kQwen3LoopMaxDistinct = 3;

// Returns true if the last kQwen3LoopWindow entries of ids consist of at
// most kQwen3LoopMaxDistinct distinct token ids.
bool IsDegenerateRepetition(const std::vector<int64_t> &ids) {
  if (static_cast<int32_t>(ids.size()) < kQwen3LoopWindow) {
    return false;
  }

  std::array<int64_t, kQwen3LoopMaxDistinct> distinct = {};
  int32_t num_distinct = 0;
  for (size_t i = ids.size() - kQwen3LoopWindow; i != ids.size(); ++i) {
    bool seen = false;
    for (int32_t k = 0; k != num_distinct; ++k) {
      if (distinct[k] == ids[i]) {
        seen = true;
        break;
      }
    }
    if (seen) {
      continue;
    }
    if (num_distinct == kQwen3LoopMaxDistinct) {
      return false;
    }
    distinct[num_distinct++] = ids[i];
  }
  return true;
}

// Removes the degenerate tail from ids: trailing tokens drawn from the token
// set of the final kQwen3LoopWindow entries, scanning no further back than
// that window so text decoded before the collapse is never removed even when
// it ends with a token the loop happens to reuse. What remains is the text
// decoded before the loop started (possibly nothing).
void TrimDegenerateTail(std::vector<int64_t> *ids) {
  std::array<int64_t, kQwen3LoopMaxDistinct> distinct = {};
  int32_t num_distinct = 0;
  for (size_t i = ids->size() - kQwen3LoopWindow; i != ids->size(); ++i) {
    bool seen = false;
    for (int32_t k = 0; k != num_distinct; ++k) {
      if (distinct[k] == (*ids)[i]) {
        seen = true;
        break;
      }
    }
    if (!seen && num_distinct < kQwen3LoopMaxDistinct) {
      distinct[num_distinct++] = (*ids)[i];
    }
  }

  const size_t window_start = ids->size() - kQwen3LoopWindow;
  size_t keep = ids->size();
  while (keep > window_start) {
    bool in_loop_set = false;
    for (int32_t k = 0; k != num_distinct; ++k) {
      if (distinct[k] == (*ids)[keep - 1]) {
        in_loop_set = true;
        break;
      }
    }
    if (!in_loop_set) {
      break;
    }
    --keep;
  }
  ids->resize(keep);
}

inline void RemoveUtf8ReplacementChars(std::string *s) {
  if (!s || s->empty()) {
    return;
  }

  const std::string kReplacement = "\xEF\xBF\xBD";
  size_t pos = 0;
  while ((pos = s->find(kReplacement, pos)) != std::string::npos) {
    s->erase(pos, kReplacement.size());
  }
}

}  // namespace

OfflineRecognizerQwen3ASRImpl::OfflineRecognizerQwen3ASRImpl(
    const OfflineRecognizerConfig &config)
    : OfflineRecognizerImpl(config),
      config_(config),
      model_(std::make_unique<OfflineQwen3ASRModel>(config.model_config)),
      tokenizer_(std::make_unique<QwenAsrTokenizer>(
          config.model_config.qwen3_asr.tokenizer)),
      rng_(config.model_config.qwen3_asr.seed) {
  InitPromptTemplateIds();
}

template <typename Manager>
OfflineRecognizerQwen3ASRImpl::OfflineRecognizerQwen3ASRImpl(
    Manager *mgr, const OfflineRecognizerConfig &config)
    : OfflineRecognizerImpl(mgr, config),
      config_(config),
      model_(std::make_unique<OfflineQwen3ASRModel>(mgr, config.model_config)),
      tokenizer_(std::make_unique<QwenAsrTokenizer>(
          mgr, config.model_config.qwen3_asr.tokenizer)),
      rng_(config.model_config.qwen3_asr.seed) {
  InitPromptTemplateIds();
}

std::unique_ptr<OfflineStream> OfflineRecognizerQwen3ASRImpl::CreateStream()
    const {
  WhisperTag tag;
  tag.dim = kQwen3MelDim;
  // Qwen3-ASR's feature extractor uses a centered STFT; the kaldi-style
  // half-shift frame offset is enough to make the 1.7B model collapse into
  // repetition loops on some inputs (k2-fsa/sherpa-onnx#3535).
  tag.align_to_stft_center = true;
  return std::make_unique<OfflineStream>(tag);
}

void OfflineRecognizerQwen3ASRImpl::InitPromptTemplateIds() {
  const std::string audio_pad = "<|audio_pad|>";
  const std::string user_suffix = "<|audio_end|><|im_end|>\n";
  const std::string assistant_text = "<|im_start|>assistant\n";

  audio_pad_ids_ = tokenizer_->Encode(audio_pad);
  prompt_ids_after_ = tokenizer_->Encode(user_suffix + assistant_text);

  if (audio_pad_ids_.empty()) {
    SHERPA_ONNX_LOGE("Failed to tokenize <|audio_pad|> for qwen3-asr prompt");
    SHERPA_ONNX_EXIT(-1);
  }

  asr_text_token_id_ = tokenizer_->GetTokenId("<asr_text>");
  if (asr_text_token_id_ < 0) {
    SHERPA_ONNX_LOGE("Failed to locate <asr_text> token id for qwen3-asr");
    SHERPA_ONNX_EXIT(-1);
  }

  // Rumble-2-Flash (Reson8 Qwen3-ASR variant) expects
  // <digits><nofiller><verbatim> in the system prompt by default; without them,
  // auto-language detection fails to emit <asr_text> reliably on non-English
  // speech.
  if (tokenizer_->GetTokenId("<digits>") >= 0 &&
      tokenizer_->GetTokenId("<nofiller>") >= 0 &&
      tokenizer_->GetTokenId("<verbatim>") >= 0) {
    default_system_control_tokens_ = "<digits><nofiller><verbatim>";
  }
}

std::vector<int64_t> OfflineRecognizerQwen3ASRImpl::BuildSourceIds(
    const std::string &hotwords, const std::string &language,
    int32_t audio_token_len, int32_t *before_len,
    int32_t *fake_audio_token_len) const {
  const std::string system_text =
      BuildQwen3SystemPromptText(hotwords, default_system_control_tokens_);
  const std::string before_utf8 = std::string(kQwen3SystemPromptPrefix) +
                                  system_text + kQwen3SystemPromptSuffix;
  std::vector<int64_t> prompt_ids_before = tokenizer_->Encode(before_utf8);

  if (before_len) {
    *before_len = static_cast<int32_t>(prompt_ids_before.size());
  }
  if (fake_audio_token_len) {
    *fake_audio_token_len = audio_token_len;
  }

  std::vector<int64_t> prompt_ids_after_with_language;
  const std::vector<int64_t> *ids_after = &prompt_ids_after_;
  if (!language.empty()) {
    auto language_ids = tokenizer_->Encode("language " + language);
    prompt_ids_after_with_language.reserve(prompt_ids_after_.size() +
                                           language_ids.size() + 1);
    prompt_ids_after_with_language.insert(prompt_ids_after_with_language.end(),
                                          prompt_ids_after_.begin(),
                                          prompt_ids_after_.end());
    prompt_ids_after_with_language.insert(prompt_ids_after_with_language.end(),
                                          language_ids.begin(),
                                          language_ids.end());
    prompt_ids_after_with_language.push_back(asr_text_token_id_);
    ids_after = &prompt_ids_after_with_language;
  }

  std::vector<int64_t> source_ids;
  size_t estimated_size =
      prompt_ids_before.size() +
      static_cast<size_t>(audio_token_len) * audio_pad_ids_.size() +
      ids_after->size();
  source_ids.reserve(estimated_size);
  source_ids.insert(source_ids.end(), prompt_ids_before.begin(),
                    prompt_ids_before.end());

  for (int32_t i = 0; i < audio_token_len; ++i) {
    source_ids.insert(source_ids.end(), audio_pad_ids_.begin(),
                      audio_pad_ids_.end());
  }

  source_ids.insert(source_ids.end(), ids_after->begin(), ids_after->end());

  return source_ids;
}

int64_t OfflineRecognizerQwen3ASRImpl::SampleTokenFromLogitsFp16OrFp32(
    const void *logits, bool is_fp16, int32_t vocab_size) const {
  if (!logits || vocab_size <= 0) {
    return 0;
  }

  int32_t best = 0;
  float best_val = -std::numeric_limits<float>::infinity();
  bool found_valid = false;

  if (is_fp16) {
    const uint16_t *p = reinterpret_cast<const uint16_t *>(logits);
    for (int32_t i = 0; i < vocab_size; ++i) {
      float v = HalfBitsToFloat(p[i]);
      if (std::isfinite(v) && v > best_val) {
        best_val = v;
        best = i;
        found_valid = true;
      }
    }
  } else {
    const float *p = reinterpret_cast<const float *>(logits);
    for (int32_t i = 0; i < vocab_size; ++i) {
      float v = p[i];
      if (std::isfinite(v) && v > best_val) {
        best_val = v;
        best = i;
        found_valid = true;
      }
    }
  }

  return found_valid ? best : 0;
}

int64_t OfflineRecognizerQwen3ASRImpl::SampleTokenFromLogits(
    const Ort::Value &logits, int32_t time_index, float temperature,
    float top_p) const {
  auto info = logits.GetTensorTypeAndShapeInfo();
  auto shape = info.GetShape();
  if (shape.size() < 3 || shape[1] <= 0 || shape[2] <= 0 || time_index < 0) {
    return 0;
  }

  const int32_t time_dim = static_cast<int32_t>(shape[1]);
  if (time_index >= time_dim) {
    return 0;
  }

  const int32_t vocab_size = static_cast<int32_t>(shape[2]);
  auto elem_type =
      static_cast<ONNXTensorElementDataType>(info.GetElementType());

  if (elem_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
      elem_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 &&
      elem_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16) {
    return 0;
  }

  const bool is_fp16 = (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 ||
                        elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16);

  const void *base =
      is_fp16 ? static_cast<const void *>(logits.GetTensorData<uint16_t>())
              : static_cast<const void *>(logits.GetTensorData<float>());

  const size_t offset = static_cast<size_t>(time_index) * vocab_size;
  const void *row = is_fp16
                        ? static_cast<const void *>(
                              reinterpret_cast<const uint16_t *>(base) + offset)
                        : static_cast<const void *>(
                              reinterpret_cast<const float *>(base) + offset);

  return SampleTokenWithTemperatureAndTopP(row, is_fp16, vocab_size,
                                           temperature, top_p);
}

int64_t OfflineRecognizerQwen3ASRImpl::SampleTokenWithTemperatureAndTopP(
    const void *logits, bool is_fp16, int32_t vocab_size, float temperature,
    float top_p, int64_t avoid_id) const {
  return Qwen3SampleTokenWithTemperatureAndTopP(
      logits, is_fp16, vocab_size, temperature, top_p, &rng_, &rng_mutex_,
      avoid_id);
}

OfflineRecognitionResult OfflineRecognizerQwen3ASRImpl::GenerateText(
    Ort::Value audio_features, int32_t audio_token_len,
    OfflineStream *stream) const {
  OfflineRecognitionResult result;
  auto memory_info =
      Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
  const auto &qwen3_config = config_.model_config.qwen3_asr;

  int32_t max_new_tokens =
      stream->GetOptionInt("max_new_tokens", qwen3_config.max_new_tokens);
  if (max_new_tokens <= 0) {
    max_new_tokens = qwen3_config.max_new_tokens;
  }

  const float temperature =
      stream->GetOptionFloat("temperature", qwen3_config.temperature);
  const float top_p = stream->GetOptionFloat("top_p", qwen3_config.top_p);

  bool all_silent = false;
  Ort::Value trimmed_audio_features = TrimAudioFeatures(
      std::move(audio_features), model_->Allocator(), &all_silent);

  auto trimmed_shape =
      trimmed_audio_features.GetTensorTypeAndShapeInfo().GetShape();
  if (trimmed_shape.size() == 3 && trimmed_shape[1] > 0) {
    audio_token_len = std::min<int32_t>(audio_token_len,
                                        static_cast<int32_t>(trimmed_shape[1]));
  }

  if (all_silent) {
    // The whole clip is silence. Force an empty result now, before any
    // hotwords/language prompt tokens are built, so they cannot bias the
    // decoder into hallucinating text for silent audio.
    audio_token_len = 0;
  }

  if (config_.model_config.debug) {
    float abs_max = TensorAbsMax(trimmed_audio_features, 1LL << 20);
    SHERPA_ONNX_LOGE(
        "qwen3-asr: audio_features shape=[%d,%d,%d] abs_max=%f "
        "audio_token_len=%d",
        static_cast<int32_t>(!trimmed_shape.empty() ? trimmed_shape[0] : -1),
        static_cast<int32_t>(trimmed_shape.size() > 1 ? trimmed_shape[1] : -1),
        static_cast<int32_t>(trimmed_shape.size() > 2 ? trimmed_shape[2] : -1),
        abs_max, audio_token_len);
  }

  if (audio_token_len <= 0) {
    result.text = "";
    return result;
  }

  // Optional per-stream hotwords via SetOption("hotwords", comma-separated
  // CSV).
  const std::string hotwords = Qwen3FormatHotwordsForPrompt(
      stream->HasOption("hotwords") ? stream->GetOption("hotwords")
                                    : qwen3_config.hotwords);

  std::string language;
  if (stream->HasOption("language")) {
    language = stream->GetOption("language");
  }

  int32_t before_len = 0;
  int32_t fake_audio_token_len = 0;
  std::vector<int64_t> source_ids = BuildSourceIds(
      hotwords, language, audio_token_len, &before_len, &fake_audio_token_len);

  int32_t context_len = static_cast<int32_t>(source_ids.size());
  if (context_len == 0) {
    result.text = "";
    return result;
  }

  std::vector<std::pair<Ort::Value, Ort::Value>> cache_kv =
      model_->CreateEmptyKVCache(1);
  const int32_t model_max_len = model_->GetMaxTotalLen();
  int32_t max_seq_len = model_max_len;
  const int32_t max_total_len_opt =
      stream->GetOptionInt("max_total_len", qwen3_config.max_total_len);
  if (max_total_len_opt > 0) {
    max_seq_len = std::min(model_max_len, max_total_len_opt);
  }

  if (!hotwords.empty()) {
    const std::string scaffold_no_hw =
        std::string(kQwen3SystemPromptPrefix) + default_system_control_tokens_ +
        kQwen3SystemPromptSuffix;
    const std::vector<int64_t> base_ids = tokenizer_->Encode(scaffold_no_hw);
    const int32_t base_before = static_cast<int32_t>(base_ids.size());
    const int32_t hotword_tokens = std::max(0, before_len - base_before);

    const int32_t tail_len = static_cast<int32_t>(prompt_ids_after_.size());
    const int32_t one_audio_len = static_cast<int32_t>(audio_pad_ids_.size());
    const int32_t room = max_seq_len - before_len - tail_len;
    const bool tight = hotword_tokens >= 48 ||
                       (one_audio_len > 0 && room < one_audio_len * 32);

    if (config_.model_config.debug || tight) {
      SHERPA_ONNX_LOGE(
          "qwen3-asr: hotwords add %d tokenizer tokens in the prompt head "
          "(before_audio=%d, scaffold_without_hotwords=%d).",
          hotword_tokens, before_len, base_before);
    }
    if (tight) {
      Qwen3LogMaxTotalLenSuggestions(max_seq_len, model_max_len);
    }
  }

  if (context_len >= max_seq_len) {
    const int32_t one_audio_len = static_cast<int32_t>(audio_pad_ids_.size());
    if (one_audio_len <= 0) {
      result.text = "";
      return result;
    }

    int32_t after_len =
        context_len - before_len - fake_audio_token_len * one_audio_len;
    if (after_len < 0) {
      after_len = 0;
    }

    const int32_t keep_audio = Qwen3PlanAudioTruncation(
        before_len, fake_audio_token_len, one_audio_len, after_len, max_seq_len,
        max_new_tokens);
    if (keep_audio < 0) {
      SHERPA_ONNX_LOGE(
          "qwen3-asr prompt scaffold exceeds max_total_len: before=%d after=%d "
          "max_total_len=%d",
          before_len, after_len, max_seq_len);
      Qwen3LogMaxTotalLenSuggestions(max_seq_len, model_max_len);
      result.text = "";
      return result;
    }

    if (keep_audio == 0) {
      SHERPA_ONNX_LOGE(
          "qwen3-asr max_total_len=%d leaves no room for audio placeholders "
          "(before=%d after=%d)",
          max_seq_len, before_len, after_len);
      Qwen3LogMaxTotalLenSuggestions(max_seq_len, model_max_len);
      result.text = "";
      return result;
    }

    if (keep_audio < fake_audio_token_len) {
      SHERPA_ONNX_LOGE(
          "qwen3-asr: context_len (%d) reaches max_total_len (%d). Truncating "
          "audio placeholders: audio_token_len=%d -> keep_audio=%d (before=%d "
          "after=%d).",
          context_len, max_seq_len, fake_audio_token_len, keep_audio,
          before_len, after_len);
      Qwen3LogMaxTotalLenSuggestions(max_seq_len, model_max_len);
      std::vector<int64_t> ids_before(source_ids.begin(),
                                      source_ids.begin() + before_len);
      std::vector<int64_t> ids_after(source_ids.end() - after_len,
                                     source_ids.end());

      source_ids.clear();
      source_ids.reserve(before_len + keep_audio * one_audio_len + after_len);
      source_ids.insert(source_ids.end(), ids_before.begin(), ids_before.end());

      for (int32_t i = 0; i < keep_audio; ++i) {
        source_ids.insert(source_ids.end(), audio_pad_ids_.begin(),
                          audio_pad_ids_.end());
      }

      source_ids.insert(source_ids.end(), ids_after.begin(), ids_after.end());

      fake_audio_token_len = keep_audio;
      audio_token_len = keep_audio;
      context_len = static_cast<int32_t>(source_ids.size());

      trimmed_audio_features = TruncateAudioFeatures(
          std::move(trimmed_audio_features), keep_audio, model_->Allocator());
    }
  }

  std::vector<int64_t> input_ids = source_ids;
  std::array<int64_t, 2> ids_shape{1, context_len};
  Ort::Value input_ids_tensor =
      Ort::Value::CreateTensor(memory_info, input_ids.data(), input_ids.size(),
                               ids_shape.data(), ids_shape.size());

  std::array<int64_t, 2> attn_mask_shape{1, context_len};
  std::vector<int64_t> attn_mask_vec(context_len, 1);
  Ort::Value attention_mask = Ort::Value::CreateTensor<int64_t>(
      memory_info, attn_mask_vec.data(), attn_mask_vec.size(),
      attn_mask_shape.data(), attn_mask_shape.size());

  Ort::Value cache_position =
      BuildCachePosition(model_->Allocator(), context_len);
  Ort::Value audio_features_view = View(&trimmed_audio_features);

  auto tmp = model_->ForwardLLM(
      std::move(input_ids_tensor), std::move(audio_features_view),
      std::move(attention_mask), cache_position, cache_kv);
  Ort::Value logits = std::move(tmp.first);
  auto kv_outputs = std::move(tmp.second);

  model_->ApplyKvDeltaInplace(&cache_kv, kv_outputs, cache_position);

  std::vector<int64_t> generated_ids;
  generated_ids.reserve(static_cast<size_t>(max_new_tokens));

  const int64_t eos_id = tokenizer_->GetEosTokenId();

  // The model also ends a transcript with <|endoftext|>: its
  // generation_config.json lists both ("eos_token_id": [151643, 151645]).
  // Decoding past it returns the token as text, followed by made-up words or
  // a repetition loop until max_new_tokens. See k2-fsa/sherpa-onnx#4294.
  const int64_t end_of_text_id = tokenizer_->GetTokenId("<|endoftext|>");
  auto is_end = [eos_id, end_of_text_id](int64_t id) {
    return id == eos_id || (end_of_text_id >= 0 && id == end_of_text_id);
  };

  auto log_shape = logits.GetTensorTypeAndShapeInfo().GetShape();
  if (log_shape.size() < 3) {
    result.text = "";
    return result;
  }

  const int32_t time_dim = static_cast<int32_t>(log_shape[1]);
  const int32_t last_idx = context_len - 1;
  if (last_idx >= time_dim) {
    if (config_.model_config.debug) {
      SHERPA_ONNX_LOGE(
          "qwen3-asr: logits time_dim (%d) < context_len (%d); "
          "cannot sample first token",
          time_dim, context_len);
    }
    result.text = "";
    return result;
  }

  int64_t next_id = SampleTokenFromLogits(logits, last_idx, temperature, top_p);

  if (is_end(next_id)) {
    if (config_.model_config.debug) {
      float abs_max = TensorAbsMax(logits, 1LL << 20);
      SHERPA_ONNX_LOGE(
          "qwen3-asr: first token is EOS (id=%d). logits_abs_max=%f "
          "context_len=%d max_total_len=%d",
          static_cast<int32_t>(next_id), abs_max, context_len, max_seq_len);
    }

    const int32_t vocab_size = static_cast<int32_t>(log_shape[2]);
    auto elem_type = static_cast<ONNXTensorElementDataType>(
        logits.GetTensorTypeAndShapeInfo().GetElementType());
    const bool is_fp16 = (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 ||
                          elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16);

    const void *base =
        is_fp16 ? static_cast<const void *>(logits.GetTensorData<uint16_t>())
                : static_cast<const void *>(logits.GetTensorData<float>());

    const size_t offset = static_cast<size_t>(last_idx) * vocab_size;
    const void *row =
        is_fp16 ? static_cast<const void *>(
                      reinterpret_cast<const uint16_t *>(base) + offset)
                : static_cast<const void *>(
                      reinterpret_cast<const float *>(base) + offset);

    next_id = SampleTokenWithTemperatureAndTopP(row, is_fp16, vocab_size,
                                                temperature, top_p, next_id);

    if (is_end(next_id)) {
      result.text = "";
      return result;
    }
  }

  generated_ids.push_back(next_id);
  int32_t cur_len = context_len;

  for (int32_t step = 1; step < max_new_tokens; ++step) {
    if (cur_len >= max_seq_len) {
      break;
    }

    if (step + 1 == max_new_tokens) {
      SHERPA_ONNX_LOGE(
          "Result is truncated. max_new_tokens %d is too small for "
          "this audio input. Please either use a shorter audio or use a "
          "larger max_new_tokens",
          max_new_tokens);
    }

    const int64_t last_token_id = next_id;
    std::vector<int64_t> one_id{last_token_id};
    std::array<int64_t, 2> one_shape{1, 1};
    Ort::Value one_tensor =
        Ort::Value::CreateTensor(memory_info, one_id.data(), one_id.size(),
                                 one_shape.data(), one_shape.size());

    std::array<int64_t, 2> mask_shape{1, 1};
    std::vector<int64_t> mask_vec(1, 1);
    Ort::Value next_attention_mask = Ort::Value::CreateTensor<int64_t>(
        memory_info, mask_vec.data(), mask_vec.size(), mask_shape.data(),
        mask_shape.size());

    std::array<int64_t, 1> cache_pos_shape{1};
    std::vector<int64_t> cache_pos_vec{static_cast<int64_t>(cur_len)};
    Ort::Value next_cache_position = Ort::Value::CreateTensor<int64_t>(
        memory_info, cache_pos_vec.data(), cache_pos_vec.size(),
        cache_pos_shape.data(), cache_pos_shape.size());

    Ort::Value audio_features_view2 = View(&trimmed_audio_features);

    auto tmp2 = model_->ForwardLLM(
        std::move(one_tensor), std::move(audio_features_view2),
        std::move(next_attention_mask), next_cache_position, cache_kv);
    logits = std::move(tmp2.first);
    auto kv_outputs2 = std::move(tmp2.second);

    model_->ApplyKvDeltaInplace(&cache_kv, kv_outputs2, next_cache_position);

    auto log_shape2 = logits.GetTensorTypeAndShapeInfo().GetShape();
    if (log_shape2.size() < 3) {
      break;
    }

    const int32_t time_dim2 = static_cast<int32_t>(log_shape2[1]);
    if (time_dim2 < 1) {
      break;
    }

    next_id = SampleTokenFromLogits(logits, time_dim2 - 1, temperature, top_p);

    if (is_end(next_id)) {
      break;
    }

    generated_ids.push_back(next_id);
    ++cur_len;

    if (IsDegenerateRepetition(generated_ids)) {
      // The decoder has collapsed into cycling over a couple of token ids;
      // it will not recover under greedy decoding and would only repeat
      // them until max_new_tokens. Stop, and drop the repetition so the
      // caller sees the text decoded before the collapse instead of a
      // window full of one syllable. Seen with the Qwen3-ASR 1.7B model on
      // some sung inputs; see k2-fsa/sherpa-onnx#3535.
      SHERPA_ONNX_LOGE(
          "qwen3-asr: decode collapsed into a repetition loop after %d "
          "tokens; truncating the repetition",
          static_cast<int32_t>(generated_ids.size()));
      TrimDegenerateTail(&generated_ids);
      break;
    }
  }

  std::vector<int64_t> cleaned_ids = generated_ids;
  if (!generated_ids.empty()) {
    const size_t prefix_window = std::min<size_t>(16, generated_ids.size());
    auto asr_text_it =
        std::find(generated_ids.begin(), generated_ids.begin() + prefix_window,
                  asr_text_token_id_);

    // Only strip a leading scaffold prefix recognized by token ID.
    if (asr_text_it != generated_ids.begin() + prefix_window &&
        asr_text_it != generated_ids.begin()) {
      std::vector<int64_t> prefix_ids(generated_ids.begin(),
                                      std::next(asr_text_it));
      std::string prefix_text = tokenizer_->Decode(prefix_ids);
      if (prefix_text.rfind("language ", 0) == 0 && prefix_text.size() >= 10 &&
          prefix_text.compare(prefix_text.size() - 10, 10, "<asr_text>") == 0) {
        cleaned_ids.assign(std::next(asr_text_it), generated_ids.end());
      }
    }
  }

  result.text = tokenizer_->Decode(cleaned_ids);
  RemoveUtf8ReplacementChars(&result.text);

  if (!cleaned_ids.empty()) {
    std::vector<std::string> all_tokens;
    all_tokens.reserve(cleaned_ids.size());
    std::string pending_bytes;

    for (int64_t token_id : cleaned_ids) {
      std::string s =
          tokenizer_->GetTokenStringStreaming(token_id, &pending_bytes);
      all_tokens.push_back(std::move(s));
    }

    if (!pending_bytes.empty() && !all_tokens.empty()) {
      all_tokens.back().append("\xEF\xBF\xBD");
    }

    result.tokens = std::move(all_tokens);
  }

  return result;
}

void OfflineRecognizerQwen3ASRImpl::DecodeStreams(OfflineStream **ss,
                                                  int32_t n) const {
  for (int32_t i = 0; i != n; ++i) {
    Decode(ss[i]);
  }
}

void OfflineRecognizerQwen3ASRImpl::Decode(OfflineStream *stream) const {
  auto memory_info =
      Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);

  std::vector<float> f = stream->GetFrames();
  if (f.empty()) {
    OfflineRecognitionResult r;
    r.text = "";
    stream->SetResult(r);
    return;
  }

  int32_t num_frames =
      static_cast<int32_t>(f.size() / static_cast<size_t>(kQwen3MelDim));
  if (static_cast<size_t>(num_frames) * static_cast<size_t>(kQwen3MelDim) !=
      f.size()) {
    OfflineRecognitionResult r;
    r.text = "";
    stream->SetResult(r);
    return;
  }
  if (num_frames < 2) {
    OfflineRecognitionResult r;
    r.text = "";
    stream->SetResult(r);
    return;
  }

  NormalizeWhisperFeatures(f.data(), num_frames, kQwen3MelDim);

  int32_t F = kQwen3MelDim;
  int32_t feat_frames = num_frames;

  std::array<int64_t, 3> conv_input_shape{1, static_cast<int64_t>(feat_frames),
                                          static_cast<int64_t>(F)};

  Ort::Value conv_input = Ort::Value::CreateTensor<float>(
      memory_info, f.data(), static_cast<size_t>(feat_frames) * F,
      conv_input_shape.data(), conv_input_shape.size());

  Ort::Value conv_output = model_->ForwardConvFrontend(std::move(conv_input));

  auto conv_shape = conv_output.GetTensorTypeAndShapeInfo().GetShape();
  if (conv_shape.size() < 3 || conv_shape[1] <= 0) {
    OfflineRecognitionResult r;
    r.text = "";
    stream->SetResult(r);
    return;
  }

  int32_t conv_num_frames = static_cast<int32_t>(conv_shape[1]);
  int32_t expected_audio_token_len =
      FeatToAudioTokensLen(feat_frames, kQwen3ChunkSize);

  int32_t valid_frames = std::min(expected_audio_token_len, conv_num_frames);
  auto mask_buf =
      std::make_unique<bool[]>(static_cast<size_t>(conv_num_frames));
  std::fill_n(mask_buf.get(), static_cast<size_t>(valid_frames), true);

  std::array<int64_t, 2> tok_mask_shape{1, conv_num_frames};
  Ort::Value feature_attention_mask = Ort::Value::CreateTensor<bool>(
      memory_info, mask_buf.get(), static_cast<size_t>(conv_num_frames),
      tok_mask_shape.data(), tok_mask_shape.size());

  Ort::Value audio_features = model_->ForwardEncoder(
      std::move(conv_output), std::move(feature_attention_mask));

  if (config_.model_config.debug) {
    SHERPA_ONNX_LOGE(
        "qwen3-asr: feat_frames=%d conv_frames=%d expected_audio_tokens=%d "
        "valid_audio_tokens=%d",
        feat_frames, conv_num_frames, expected_audio_token_len, valid_frames);
  }

  OfflineRecognitionResult r =
      GenerateText(std::move(audio_features), valid_frames, stream);

  r.text = ApplyHomophoneReplacer(std::move(r.text));

  stream->SetResult(r);
}

#if __ANDROID_API__ >= 9
template OfflineRecognizerQwen3ASRImpl::OfflineRecognizerQwen3ASRImpl(
    AAssetManager *mgr, const OfflineRecognizerConfig &config);
#endif

#if __OHOS__
template OfflineRecognizerQwen3ASRImpl::OfflineRecognizerQwen3ASRImpl(
    NativeResourceManager *mgr, const OfflineRecognizerConfig &config);
#endif

}  // namespace sherpa_onnx
