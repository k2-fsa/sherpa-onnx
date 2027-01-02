// sherpa-onnx/csrc/offline-recognizer-qwen3-asr-impl-test.cc
//
// Copyright (c)  2026  fra-shipper

#include "sherpa-onnx/csrc/offline-recognizer-qwen3-asr-impl.h"

#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "sherpa-onnx/csrc/math.h"
#include "sherpa-onnx/csrc/onnx-utils.h"
#include "sherpa-onnx/csrc/qwen-asr-tokenizer.h"

namespace sherpa_onnx {
namespace {

void MakeDir(const std::string &dir) {
#ifdef _WIN32
  _mkdir(dir.c_str());
#else
  mkdir(dir.c_str(), 0755);
#endif
}

void RemoveDir(const std::string &dir) {
#ifdef _WIN32
  _rmdir(dir.c_str());
#else
  rmdir(dir.c_str());
#endif
}

}  // namespace

// Regression test for https://github.com/k2-fsa/sherpa-onnx/issues/3509
//
// When every frame of audio_features is silence, TrimAudioFeatures() must
// report that via |all_silent| so that GenerateText() can short-circuit to
// an empty result before any hotwords/language prompt tokens are built.
// Previously the all-silent case was indistinguishable from "nothing needed
// trimming", so decoding proceeded and the hotwords/language prompt could
// bias the LLM decoder into hallucinating text for silent audio.
TEST(TrimAudioFeatures, AllSilentSetsFlag) {
  Ort::AllocatorWithDefaultOptions allocator;

  constexpr int32_t kFrames = 5;
  constexpr int32_t kDim = 4;
  std::array<int64_t, 3> shape{1, kFrames, kDim};
  Ort::Value audio_features =
      Ort::Value::CreateTensor<float>(allocator, shape.data(), shape.size());

  float *p = audio_features.GetTensorMutableData<float>();
  std::memset(p, 0, sizeof(float) * kFrames * kDim);

  bool all_silent = false;
  Ort::Value trimmed =
      TrimAudioFeatures(std::move(audio_features), allocator, &all_silent);

  EXPECT_TRUE(all_silent);

  auto trimmed_shape = trimmed.GetTensorTypeAndShapeInfo().GetShape();
  ASSERT_EQ(trimmed_shape.size(), 3u);
  EXPECT_EQ(trimmed_shape[1], kFrames);
}

TEST(TrimAudioFeatures, TrailingSilenceIsTrimmedAndFlagStaysFalse) {
  Ort::AllocatorWithDefaultOptions allocator;

  constexpr int32_t kFrames = 5;
  constexpr int32_t kValidFrames = 3;
  constexpr int32_t kDim = 4;
  std::array<int64_t, 3> shape{1, kFrames, kDim};
  Ort::Value audio_features =
      Ort::Value::CreateTensor<float>(allocator, shape.data(), shape.size());

  float *p = audio_features.GetTensorMutableData<float>();
  std::memset(p, 0, sizeof(float) * kFrames * kDim);
  for (int32_t a = 0; a < kValidFrames; ++a) {
    p[a * kDim] = 1.0f;
  }

  bool all_silent = false;
  Ort::Value trimmed =
      TrimAudioFeatures(std::move(audio_features), allocator, &all_silent);

  EXPECT_FALSE(all_silent);

  auto trimmed_shape = trimmed.GetTensorTypeAndShapeInfo().GetShape();
  ASSERT_EQ(trimmed_shape.size(), 3u);
  EXPECT_EQ(trimmed_shape[1], kValidFrames);
}

TEST(TrimAudioFeatures, NoTrailingSilenceFlagStaysFalse) {
  Ort::AllocatorWithDefaultOptions allocator;

  constexpr int32_t kFrames = 3;
  constexpr int32_t kDim = 4;
  std::array<int64_t, 3> shape{1, kFrames, kDim};
  Ort::Value audio_features =
      Ort::Value::CreateTensor<float>(allocator, shape.data(), shape.size());

  float *p = audio_features.GetTensorMutableData<float>();
  for (int32_t i = 0; i < kFrames * kDim; ++i) {
    p[i] = 1.0f;
  }

  bool all_silent = false;
  Ort::Value trimmed =
      TrimAudioFeatures(std::move(audio_features), allocator, &all_silent);

  EXPECT_FALSE(all_silent);

  auto trimmed_shape = trimmed.GetTensorTypeAndShapeInfo().GetShape();
  ASSERT_EQ(trimmed_shape.size(), 3u);
  EXPECT_EQ(trimmed_shape[1], kFrames);
}

TEST(QwenAsrTokenizer, EncodesSpecialAddedControlTokensAtomically) {
  const std::string tmp_dir = "sherpa_onnx_qwen_tok_test_tmp";
  const std::string vocab_path = tmp_dir + "/vocab.json";
  const std::string merges_path = tmp_dir + "/merges.txt";
  const std::string config_path = tmp_dir + "/tokenizer_config.json";
  MakeDir(tmp_dir);

  {
    std::ofstream f(vocab_path);
    f << R"({"a": 1, "Ċ": 2, "<": 3, ">": 4, "d": 5, "i": 6, "g": 7, "t": 8, )"
      << R"("s": 9, "n": 10, "o": 11, "f": 12, "l": 13, "e": 14, "r": 15, )"
      << R"("v": 16, "b": 17, "m": 19})";
  }
  {
    std::ofstream f(merges_path);
    f << "#version: 0.2\n";
  }
  {
    std::ofstream f(config_path);
    f << R"({
      "added_tokens_decoder": {
        "100": {"content": "<|im_start|>", "special": true},
        "101": {"content": "<|im_end|>", "special": true},
        "102": {"content": "<asr_text>", "special": false},
        "103": {"content": "<digits>", "special": true},
        "104": {"content": "<nodigits>", "special": true},
        "105": {"content": "<nofiller>", "special": true},
        "106": {"content": "<verbatim>", "special": true}
      }
    })";
  }

  QwenAsrTokenizer tok(tmp_dir);
  const std::vector<int64_t> ids =
      tok.Encode("<|im_start|>a\n<digits><nofiller><verbatim><|im_end|>\n");
  const std::vector<int64_t> expected{100, 1, 2, 103, 105, 106, 101, 2};
  EXPECT_EQ(ids, expected);
  EXPECT_EQ(tok.Decode({103, 105, 106}), "<digits><nofiller><verbatim>");

  const std::vector<int64_t> no_digits_ids = tok.Encode("<nodigits>");
  EXPECT_EQ(no_digits_ids, (std::vector<int64_t>{104}));

  std::remove(vocab_path.c_str());
  std::remove(merges_path.c_str());
  std::remove(config_path.c_str());
  RemoveDir(tmp_dir);
}

TEST(BuildQwen3SystemPromptText, PrependsDefaultControlTokensWhenApplicable) {
  const std::string ctl = "<digits><nofiller><verbatim>";
  EXPECT_EQ(BuildQwen3SystemPromptText("", ctl), ctl);
  EXPECT_EQ(BuildQwen3SystemPromptText("foo bar", ctl), ctl + "foo bar");
  EXPECT_EQ(BuildQwen3SystemPromptText("<nodigits><filler><noverbatim>", ctl),
            "<nodigits><filler><noverbatim>");
  EXPECT_EQ(BuildQwen3SystemPromptText("<digits><nofiller><verbatim>foo", ctl),
            "<digits><nofiller><verbatim>foo");
  EXPECT_EQ(BuildQwen3SystemPromptText("foo bar", ""), "foo bar");
  EXPECT_EQ(BuildQwen3SystemPromptText("", ""), "");
}

TEST(Qwen3PlanAudioTruncation, PreservesClipsWithDecodeHeadroom) {
  EXPECT_EQ(Qwen3PlanAudioTruncation(/*before_len=*/20, /*audio_token_len=*/300,
                                     /*one_audio_len=*/1, /*after_len=*/8,
                                     /*max_seq_len=*/512,
                                     /*max_new_tokens=*/128),
            300);
}

TEST(Qwen3PlanAudioTruncation, ReservesDecodeRoomOnOverflowAndExactCapacity) {
  // available = 512 - 20 - 8 = 484; reserve = min(127, 484 / 4) = 121 -> 363.
  const int32_t overflow = Qwen3PlanAudioTruncation(
      /*before_len=*/20, /*audio_token_len=*/600, /*one_audio_len=*/1,
      /*after_len=*/8, /*max_seq_len=*/512, /*max_new_tokens=*/128);
  EXPECT_EQ(overflow, 363);
  EXPECT_LT(20 + overflow + 8, 512);

  // Exact capacity (context_len == 512) also reserves decode room when
  // max_new_tokens > 1 so decoding does not stop after a single token.
  const int32_t exact = Qwen3PlanAudioTruncation(
      /*before_len=*/20, /*audio_token_len=*/484, /*one_audio_len=*/1,
      /*after_len=*/8, /*max_seq_len=*/512, /*max_new_tokens=*/128);
  EXPECT_EQ(exact, 363);

  // When only one token is requested, exact capacity needs no extra KV slots.
  const int32_t single = Qwen3PlanAudioTruncation(
      /*before_len=*/20, /*audio_token_len=*/484, /*one_audio_len=*/1,
      /*after_len=*/8, /*max_seq_len=*/512, /*max_new_tokens=*/1);
  EXPECT_EQ(single, 484);
}

TEST(Qwen3PlanAudioTruncation, ReportsScaffoldOverflowAndNoAudioRoom) {
  EXPECT_LT(Qwen3PlanAudioTruncation(500, 10, 1, 20, 512, 128), 0);
  EXPECT_EQ(Qwen3PlanAudioTruncation(504, 10, 1, 8, 512, 128), 0);
}

TEST(Qwen3PlanAudioTruncation, ReservesDecodeSlotForSmallBudgets) {
  // available = 2 or 3: reserve at least 1 decode slot while keeping >= 1
  // audio token.
  EXPECT_EQ(Qwen3PlanAudioTruncation(502, 3, 1, 8, 512, 128), 1);
  EXPECT_EQ(Qwen3PlanAudioTruncation(501, 3, 1, 8, 512, 128), 2);
  // available = 1: still keeps the single audio placeholder.
  EXPECT_EQ(Qwen3PlanAudioTruncation(503, 3, 1, 8, 512, 128), 1);
}

namespace {

int64_t ReferenceFullSortTopP(const std::vector<float> &logits,
                              float temperature, float top_p, std::mt19937 *rng,
                              int64_t avoid_id = -1) {
  const int32_t vocab_size = static_cast<int32_t>(logits.size());
  std::vector<float> probs(vocab_size, 0.0f);
  float max_logit = -std::numeric_limits<float>::infinity();
  for (int32_t i = 0; i < vocab_size; ++i) {
    if (avoid_id >= 0 && i == avoid_id) {
      probs[i] = -std::numeric_limits<float>::infinity();
      continue;
    }
    if (!std::isfinite(logits[i])) {
      probs[i] = -std::numeric_limits<float>::infinity();
      continue;
    }
    probs[i] = logits[i] / temperature;
    max_logit = std::max(max_logit, probs[i]);
  }
  float sum = 0.0f;
  for (int32_t i = 0; i < vocab_size; ++i) {
    if (!std::isfinite(probs[i])) {
      probs[i] = 0.0f;
      continue;
    }
    probs[i] = std::exp(probs[i] - max_logit);
    sum += probs[i];
  }
  std::vector<std::pair<int32_t, float>> prob_idx;
  prob_idx.reserve(vocab_size);
  for (int32_t i = 0; i < vocab_size; ++i) {
    if (probs[i] > 0.0f) {
      prob_idx.emplace_back(i, probs[i]);
    }
  }
  std::sort(prob_idx.begin(), prob_idx.end(),
            [](const auto &a, const auto &b) {
              return a.second > b.second ||
                     (a.second == b.second && a.first < b.first);
            });
  float kept_sum = 0.0f;
  int32_t cutoff = static_cast<int32_t>(prob_idx.size());
  for (int32_t i = 0; i < static_cast<int32_t>(prob_idx.size()); ++i) {
    kept_sum += prob_idx[i].second;
    if (kept_sum / sum >= top_p) {
      cutoff = i + 1;
      break;
    }
  }
  float r = std::uniform_real_distribution<float>(0.0f, kept_sum)(*rng);
  float cumsum = 0.0f;
  for (int32_t i = 0; i < cutoff; ++i) {
    cumsum += prob_idx[i].second;
    if (r <= cumsum) {
      return prob_idx[i].first;
    }
  }
  return prob_idx[cutoff - 1].first;
}

}  // namespace

TEST(Qwen3SampleTokenWithTemperatureAndTopP,
     MatchesFullSortOracleAcrossShapes) {
  constexpr int32_t kVocab = 4096;
  std::mt19937 gen(123);
  std::normal_distribution<float> noise(0.0f, 1.5f);

  // 1) Peaked ASR-like logits (small nucleus, hits lower-bound filter).
  std::vector<float> peaked(kVocab);
  for (int32_t i = 0; i < kVocab; ++i) peaked[i] = -8.0f + noise(gen);
  peaked[42] = 12.0f;
  peaked[100] = 11.2f;
  peaked[777] = 10.5f;
  peaked[999] = std::numeric_limits<float>::quiet_NaN();

  // 2) Broad/flat logits (nucleus spans > 64 tokens, exercises multi-step
  // partial_sort expansion).
  std::vector<float> broad(kVocab);
  for (int32_t i = 0; i < kVocab; ++i) broad[i] = 0.05f * noise(gen);

  std::mutex mu;
  for (const auto *logits : {&peaked, &broad}) {
    for (float top_p : {0.5f, 0.8f, 0.95f}) {
      std::mt19937 rng_fast(2026);
      std::mt19937 rng_ref(2026);
      for (int32_t draw = 0; draw < 20; ++draw) {
        const int64_t got = Qwen3SampleTokenWithTemperatureAndTopP(
            logits->data(), /*is_fp16=*/false, kVocab, /*temperature=*/0.8f,
            top_p, &rng_fast, &mu, /*avoid_id=*/42);
        const int64_t ref = ReferenceFullSortTopP(*logits, 0.8f, top_p,
                                                  &rng_ref, /*avoid_id=*/42);
        EXPECT_EQ(got, ref) << "top_p=" << top_p << " draw=" << draw;
      }
    }
  }

  // 3) FP16 logits + non-finite / zero top_p greedy fallback respects avoid_id.
  std::vector<uint16_t> fp16_logits(16);
  for (int32_t i = 0; i < 16; ++i) {
    fp16_logits[i] = FloatToHalfBits(static_cast<float>(i));
  }
  std::mt19937 rng_greedy(7);
  EXPECT_EQ(Qwen3SampleTokenWithTemperatureAndTopP(
                fp16_logits.data(), /*is_fp16=*/true, 16,
                /*temperature=*/1.0f, /*top_p=*/0.0f, &rng_greedy, &mu,
                /*avoid_id=*/15),
            14);
  EXPECT_EQ(Qwen3SampleTokenWithTemperatureAndTopP(
                fp16_logits.data(), /*is_fp16=*/true, 16,
                std::numeric_limits<float>::quiet_NaN(), 0.8f, &rng_greedy, &mu,
                /*avoid_id=*/15),
            14);

  // 4) Full-vocab draw (top_p == 1.0) must never pick zero-probability or
  // avoided tokens at index 0 or vocab_size - 1.
  std::vector<float> zero_ends = {
      -std::numeric_limits<float>::infinity(), 1.0f,
      -std::numeric_limits<float>::infinity()};
  std::mt19937 rng_full(0);
  for (int32_t draw = 0; draw < 64; ++draw) {
    EXPECT_EQ(Qwen3SampleTokenWithTemperatureAndTopP(
                  zero_ends.data(), /*is_fp16=*/false, 3,
                  /*temperature=*/1.0f, /*top_p=*/1.0f, &rng_full, &mu,
                  /*avoid_id=*/0),
              1);
  }
}

}  // namespace sherpa_onnx
