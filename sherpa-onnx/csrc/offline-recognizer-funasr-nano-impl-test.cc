// sherpa-onnx/csrc/offline-recognizer-funasr-nano-impl-test.cc
//
// Copyright (c)  2026  kyo-zzz

#include "sherpa-onnx/csrc/offline-recognizer-funasr-nano-impl.h"

#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <cstdio>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "gtest/gtest.h"
#include "sherpa-onnx/csrc/funasr-nano-tokenizer.h"

namespace sherpa_onnx {

namespace {

std::string ContextPrefix() {
  return
      "请结合上下文信息，更加准确地完成语音转写任务。如果没有相关信息，我们会"
      "留空。\n\n\n"
      "**上下文信息：**\n\n\n";
}

}  // namespace

TEST(FunASRNanoBuildUserPrompt, DefaultsPreserveUserPrompt) {
  OfflineFunASRNanoModelConfig config;
  OfflineStream stream{FeatureExtractorConfig{}};
  EXPECT_EQ(FunASRNanoBuildUserPrompt(config, stream), "语音转写：");

  config.user_prompt = "前文：乙酸乙酯。\n语音转写：";
  EXPECT_EQ(FunASRNanoBuildUserPrompt(config, stream), config.user_prompt);
}

TEST(FunASRNanoBuildUserPrompt, MissingOptionsUseConfig) {
  OfflineFunASRNanoModelConfig config;
  config.hotwords = "Sherpa, FunASR";
  config.language = "中文";
  config.itn = false;
  config.user_prompt = "custom prompt";
  OfflineStream stream{FeatureExtractorConfig{}};

  EXPECT_EQ(FunASRNanoBuildUserPrompt(config, stream),
            ContextPrefix() +
                "热词列表：[Sherpa, FunASR]\n语音转写成中文，不进行文本规整：");
}

TEST(FunASRNanoBuildUserPrompt, HotwordsOverrideAndUseExistingParsing) {
  OfflineFunASRNanoModelConfig config;
  config.hotwords = "default hotword";
  config.language = "中文";
  config.itn = false;
  OfflineStream stream{FeatureExtractorConfig{}};
  stream.SetOption("hotwords", " 酯，Sherpa； FunASR;\n\t");

  EXPECT_EQ(FunASRNanoBuildUserPrompt(config, stream),
            ContextPrefix() +
                "热词列表：[酯, Sherpa, FunASR]\n"
                "语音转写成中文，不进行文本规整：");
}

TEST(FunASRNanoBuildUserPrompt, LanguageAndItnOverrideIndependently) {
  OfflineFunASRNanoModelConfig config;
  config.language = "中文";
  config.itn = false;
  OfflineStream stream{FeatureExtractorConfig{}};

  stream.SetOption("language", "英文");
  EXPECT_EQ(FunASRNanoBuildUserPrompt(config, stream),
            "语音转写成英文，不进行文本规整：");
  for (const auto &value : {"1", "2", "-1"}) {
    stream.SetOption("itn", value);
    EXPECT_EQ(FunASRNanoBuildUserPrompt(config, stream), "语音转写成英文：");
  }
  stream.SetOption("itn", "0");
  EXPECT_EQ(FunASRNanoBuildUserPrompt(config, stream),
            "语音转写成英文，不进行文本规整：");
}

TEST(FunASRNanoBuildUserPrompt, UserPromptOverrideIsVerbatim) {
  OfflineFunASRNanoModelConfig config;
  OfflineStream stream{FeatureExtractorConfig{}};
  const std::string prompt = "前文：乙酸乙酯。\n\n语音转写：";
  stream.SetOption("user_prompt", prompt);

  EXPECT_EQ(FunASRNanoBuildUserPrompt(config, stream), prompt);
}

TEST(FunASRNanoBuildUserPrompt, EmptyOptionsClearConfig) {
  OfflineFunASRNanoModelConfig config;
  config.hotwords = "config hotword";
  config.language = "中文";
  config.itn = false;
  config.user_prompt = "config prompt";
  OfflineStream stream{FeatureExtractorConfig{}};
  stream.SetOption("hotwords", "");
  stream.SetOption("language", "");
  stream.SetOption("itn", "1");

  EXPECT_EQ(FunASRNanoBuildUserPrompt(config, stream), config.user_prompt);
  stream.SetOption("user_prompt", "stream context");
  EXPECT_EQ(FunASRNanoBuildUserPrompt(config, stream), "stream context");
  stream.SetOption("user_prompt", "");
  // An explicitly empty user prompt uses the existing standard task prompt,
  // rather than falling back to the nonempty recognizer-level prompt.
  EXPECT_EQ(FunASRNanoBuildUserPrompt(config, stream), "语音转写：");
}

TEST(FunASRNanoBuildUserPrompt, StructuredOptionsRetainPromptPrecedence) {
  OfflineFunASRNanoModelConfig config;
  OfflineStream stream{FeatureExtractorConfig{}};
  stream.SetOption("user_prompt", "custom context");
  stream.SetOption("hotwords", "酯");
  EXPECT_EQ(FunASRNanoBuildUserPrompt(config, stream),
            ContextPrefix() + "热词列表：[酯]\n语音转写：");

  stream.SetOption("hotwords", "");
  stream.SetOption("itn", "0");
  EXPECT_EQ(FunASRNanoBuildUserPrompt(config, stream),
            "语音转写，不进行文本规整：");
}

TEST(FunASRNanoBuildUserPrompt, InvalidItnUsesConfig) {
  OfflineFunASRNanoModelConfig config;
  OfflineStream stream{FeatureExtractorConfig{}};
  for (const auto &value : {"", "invalid", "1x", "2147483648"}) {
    stream.SetOption("itn", value);
    config.itn = false;
    EXPECT_EQ(FunASRNanoBuildUserPrompt(config, stream),
              "语音转写，不进行文本规整：");
    config.itn = true;
    EXPECT_EQ(FunASRNanoBuildUserPrompt(config, stream), config.user_prompt);
  }
}

TEST(FunASRNanoBuildUserPrompt, StreamsAndConfigRemainIndependent) {
  OfflineFunASRNanoModelConfig config;
  config.hotwords = "default hotword";
  config.language = "中文";
  config.itn = false;
  config.user_prompt = "default context";
  const std::string original_config = config.ToString();
  OfflineStream first{FeatureExtractorConfig{}};
  OfflineStream second{FeatureExtractorConfig{}};
  OfflineStream defaults{FeatureExtractorConfig{}};

  first.SetOption("hotwords", "");
  first.SetOption("language", "");
  first.SetOption("itn", "1");
  first.SetOption("user_prompt", "first context");
  second.SetOption("hotwords", "second hotword");
  const std::string default_prompt =
      FunASRNanoBuildUserPrompt(config, defaults);
  const std::string second_prompt =
      ContextPrefix() +
      "热词列表：[second hotword]\n语音转写成中文，不进行文本规整：";

  for (int32_t i = 0; i != 2; ++i) {
    EXPECT_EQ(FunASRNanoBuildUserPrompt(config, first), "first context");
    EXPECT_EQ(FunASRNanoBuildUserPrompt(config, second), second_prompt);
    EXPECT_EQ(FunASRNanoBuildUserPrompt(config, defaults), default_prompt);
  }
  EXPECT_EQ(config.ToString(), original_config);
  EXPECT_FALSE(defaults.HasOption("hotwords"));
  EXPECT_FALSE(second.HasOption("user_prompt"));
  EXPECT_EQ(first.GetOption("user_prompt"), "first context");
}

// Digital silence produces constant fbank frames (dither is disabled for this
// model family), so FunASRNanoAudioIsSilent() must report silence for them
// and signal for any varying content. DecodeStreams() uses this to return an
// empty transcript before hotwords/language prompt tokens can bias the LLM
// decoder into hallucinating text for silent audio, mirroring the Qwen3-ASR
// recognizer.
TEST(FunASRNanoAudioIsSilent, ConstantFramesAreSilence) {
  // LFR stacks feature_dim*window floats per output frame; the values are
  // identical for a constant input.
  std::vector<float> features = {2.5f, 2.5f, 2.5f, 2.5f, 2.5f, 2.5f};
  EXPECT_TRUE(FunASRNanoAudioIsSilent(features.data(), features.size()));
}

TEST(FunASRNanoAudioIsSilent, RepeatedNonUniformFramesAreSignal) {
  // alternating values still vary frame to frame, so this is signal
  std::vector<float> features = {1.0f, 2.0f, 1.0f, 2.0f};
  EXPECT_FALSE(FunASRNanoAudioIsSilent(features.data(), features.size()));
}

TEST(FunASRNanoAudioIsSilent, VaryingFramesAreSignal) {
  std::vector<float> features = {2.5f, 2.5f, -1.25f, 2.5f, 2.5f, 2.5f};
  EXPECT_FALSE(FunASRNanoAudioIsSilent(features.data(), features.size()));
}

TEST(FunASRNanoAudioIsSilent, ZerosAreSilence) {
  std::vector<float> features(64, 0.0f);
  EXPECT_TRUE(FunASRNanoAudioIsSilent(features.data(), features.size()));
}

TEST(FunASRNanoAudioIsSilent, SingleValueIsSilence) {
  // A single frame carries no variation to inspect.
  std::vector<float> features = {2.5f};
  EXPECT_TRUE(FunASRNanoAudioIsSilent(features.data(), features.size()));
}

TEST(FunASRNanoAudioIsSilent, EmptyInputIsNotSilence) {
  // An empty input is handled by the caller (num_frames <= 0), not here.
  float unused = 0;
  EXPECT_FALSE(FunASRNanoAudioIsSilent(&unused, 0));
}

TEST(FunASRNanoTokenizer, EncodesConcurrentlyAndRoundTripsByteLevelTokens) {
  const std::string tmp_dir = "sherpa_onnx_funasr_tok_test_tmp";
  const std::string vocab_path = tmp_dir + "/vocab.json";
  const std::string merges_path = tmp_dir + "/merges.txt";
  const std::string tok_path = tmp_dir + "/tokenizer.json";
#ifdef _WIN32
  _mkdir(tmp_dir.c_str());
#else
  mkdir(tmp_dir.c_str(), 0755);
#endif

  {
    std::ofstream f(vocab_path);
    f << R"({
      "a": 1, "b": 2, "c": 3, "d": 4, "ab": 5, "cd": 6, "abcd": 7,
      "Ġ": 8, "0": 9, "1": 10, "2": 11, "3": 12,
      "\u00e4": 13, "\u00b8": 14, "\u0143": 15
    })";
  }
  {
    std::ofstream f(merges_path, std::ios::binary);
    f << "#version: 0.2\r\n"
      << "\r\n"
      << "a b\r\n"
      << "c d\r\n"
      << "ab cd\r\n";
  }
  {
    std::ofstream f(tok_path);
    f << R"({
      "added_tokens": [
        {"id": 100, "content": "<|im_start|>", "special": true},
        {"id": 101, "content": "<|im_end|>", "special": true}
      ]
    })";
  }

  FunASRNanoTokenizer tok(tmp_dir);

  EXPECT_EQ(tok.Encode("<|im_start|>abcd<|im_end|>"),
            (std::vector<int64_t>{100, 7, 101}));
  EXPECT_EQ(tok.Decode({100, 7, 101}), "abcd");
  EXPECT_EQ(tok.Decode({13, 14, 15}), "中");

  std::string pending;
  EXPECT_EQ(tok.GetTokenStringStreaming(13, &pending), "");
  EXPECT_EQ(tok.GetTokenStringStreaming(14, &pending), "");
  EXPECT_EQ(tok.GetTokenStringStreaming(15, &pending), "中");
  EXPECT_TRUE(pending.empty());

  constexpr int32_t kNumThreads = 8;
  constexpr int32_t kItersPerThread = 50;
  std::vector<std::thread> threads;
  threads.reserve(kNumThreads);
  for (int32_t t = 0; t < kNumThreads; ++t) {
    threads.emplace_back([&tok, t]() {
      const std::string suffix(static_cast<size_t>(t % 4) + 1, 'a');
      const std::string word = "abcd" + suffix;
      std::vector<int64_t> expected = {7};
      expected.insert(expected.end(), static_cast<size_t>(t % 4) + 1, 1);
      for (int32_t i = 0; i < kItersPerThread; ++i) {
        EXPECT_EQ(tok.Encode(word), expected);
      }
    });
  }
  for (auto &th : threads) {
    th.join();
  }

  std::remove(vocab_path.c_str());
  std::remove(merges_path.c_str());
  std::remove(tok_path.c_str());
#ifdef _WIN32
  _rmdir(tmp_dir.c_str());
#else
  rmdir(tmp_dir.c_str());
#endif
}

}  // namespace sherpa_onnx
