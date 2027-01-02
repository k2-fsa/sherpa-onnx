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

#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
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

TEST(QwenAsrTokenizer, ParsesVocabAndMergesWithNonIntFieldsAndCrlf) {
  const std::string tmp_dir = "sherpa_onnx_qwen_tok_sax_test_tmp";
  const std::string vocab_path = tmp_dir + "/vocab.json";
  const std::string merges_path = tmp_dir + "/merges.txt";
  const std::string config_path = tmp_dir + "/tokenizer_config.json";
  MakeDir(tmp_dir);

  {
    std::ofstream f(vocab_path);
    f << R"({
      "ignored_obj": {"nested": 99},
      "ignored_arr": [1, 2],
      "ignored_str": "x",
      "ignored_float": 1.5,
      "ignored_bool": true,
      "ignored_null": null,
      "ignored_neg": -1,
      "h": 1,
      "i": 2,
      "hi": 3,
      "Ġ": 4,
      "Ġhi": 5,
      "\u00e4": 6,
      "\u00b8": 7,
      "\u0143": 8,
      "dup": 12,
      "dup": 13,
      "cleared_null": 14,
      "cleared_null": null,
      "cleared_obj": 15,
      "cleared_obj": {"nested": 1},
      "z_col": 16,
      "a_col": 16
    }   )";
  }
  {
    std::ofstream f(merges_path, std::ios::binary);
    f << "#version: 0.2\r\n"
      << "\r\n"
      << "malformed_single_col\r\n"
      << "h i\r\n"
      << "Ġ   hi\r\n";
  }
  {
    std::ofstream f(config_path);
    f << R"({
      "added_tokens_decoder": {
        "10": {"content": "<|im_start|>", "special": true},
        "11": {"content": "<|im_end|>", "special": true}
      }
    })";
  }

  QwenAsrTokenizer tok(tmp_dir);
  const std::vector<int64_t> ids = tok.Encode("<|im_start|>hi hi<|im_end|>");
  EXPECT_EQ(ids, (std::vector<int64_t>{10, 3, 5, 11}));
  EXPECT_EQ(tok.Decode(ids), "hi hi");

  // Multi-byte UTF-8 ("中" = E4 B8 AD) decoded across byte-level tokens.
  EXPECT_EQ(tok.Decode({6, 7, 8}), "中");
  std::string pending;
  EXPECT_EQ(tok.GetTokenStringStreaming(6, &pending), "");
  EXPECT_EQ(tok.GetTokenStringStreaming(7, &pending), "");
  EXPECT_EQ(tok.GetTokenStringStreaming(8, &pending), "中");
  EXPECT_TRUE(pending.empty());

  // Repeated keys retain only their final valid value; overwritten keys leave
  // no stale reverse entry; duplicate IDs keep the lexicographically last key.
  EXPECT_EQ(tok.Decode({12}), "");
  EXPECT_EQ(tok.Decode({13}), "dup");
  EXPECT_EQ(tok.Decode({14}), "");
  EXPECT_EQ(tok.Decode({15}), "");
  EXPECT_EQ(tok.Decode({16}), "z_col");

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

}  // namespace sherpa_onnx
