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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "sherpa-onnx/csrc/onnx-utils.h"
#include "sherpa-onnx/csrc/qwen-asr-tokenizer.h"
#include "sherpa-onnx/csrc/qwen3-asr-continuation.h"
#include "sherpa-onnx/csrc/qwen3-asr-simulated-streaming.h"
#include "sherpa-onnx/csrc/wave-reader.h"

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

class QwenContinuationTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const char *dir = std::getenv("QWEN3_TEST_MODEL_DIR");
    if (!dir) {
      GTEST_SKIP() << "Run scripts/qwen3-asr/test-continuation.py";
    }
    dir_ = dir;
    config_.model_config.qwen3_asr.conv_frontend = dir_ + "/conv.onnx";
    config_.model_config.qwen3_asr.encoder = dir_ + "/encoder.onnx";
    config_.model_config.qwen3_asr.decoder = dir_ + "/eos.onnx";
    config_.model_config.qwen3_asr.tokenizer = dir_ + "/tokenizer";
    config_.model_config.num_threads = 1;
  }
  Qwen3ASRContinuationResult Run(OfflineRecognizerQwen3ASRImpl &impl,
                                 const std::vector<int64_t> &prefix,
                                 const std::string &language = "",
                                 int32_t max_len = 512, int32_t max_new = 128) {
    auto s = impl.CreateStream();
    std::vector<float> pcm(32000, 0.1f);
    s->AcceptWaveform(16000, pcm.data(), pcm.size());
    s->SetOption("language", language);
    s->SetOption("max_total_len", std::to_string(max_len));
    s->SetOption("max_new_tokens", std::to_string(max_new));
    return impl.DecodeWithPrefix(s.get(), {prefix, true});
  }
  std::string dir_;
  OfflineRecognizerConfig config_;
};

TEST_F(QwenContinuationTest, NonemptyPrefixAllowsImmediateEos) {
  OfflineRecognizerQwen3ASRImpl impl(config_);
  auto r = Run(impl, {32, 33});
  EXPECT_EQ(r.stop_reason, Qwen3ASRStopReason::kEos);
  EXPECT_EQ(r.generated_tokens, 0);
  EXPECT_EQ(r.decoder_calls, 1);
  EXPECT_EQ(r.raw_output_ids, (std::vector<int64_t>{32, 33}));
  EXPECT_EQ(r.result.text, "AB");
  auto legacy = impl.CreateStream();
  std::vector<float> pcm(32000, 0.1f);
  legacy->AcceptWaveform(16000, pcm.data(), pcm.size());
  auto *p = legacy.get();
  impl.DecodeStreams(&p, 1);
  EXPECT_EQ(legacy->GetResult().text, "A");
  EXPECT_EQ(Run(impl, {}).result.text, "A");
}

TEST_F(QwenContinuationTest, AlternateEosPreservesNonemptyPrefix) {
  config_.model_config.qwen3_asr.decoder = dir_ + "/alt_eos.onnx";
  OfflineRecognizerQwen3ASRImpl impl(config_);
  auto r = Run(impl, {32, 33}, "", 512, 3);
  EXPECT_EQ(r.stop_reason, Qwen3ASRStopReason::kEos);
  EXPECT_EQ(r.generated_tokens, 0);
  EXPECT_EQ(r.decoder_calls, 1);
  EXPECT_EQ(r.raw_output_ids, (std::vector<int64_t>{32, 33}));
  EXPECT_EQ(r.result.text, "AB");
}

TEST_F(QwenContinuationTest, AlternateEosKeepsEmptyPrefixFallback) {
  config_.model_config.qwen3_asr.decoder = dir_ + "/alt_eos.onnx";
  OfflineRecognizerQwen3ASRImpl impl(config_);
  auto r = Run(impl, {}, "", 512, 3);
  EXPECT_EQ(r.stop_reason, Qwen3ASRStopReason::kEos);
  EXPECT_EQ(r.generated_tokens, 1);
  EXPECT_EQ(r.decoder_calls, 2);
  EXPECT_EQ(r.raw_output_ids, (std::vector<int64_t>{32}));
  EXPECT_EQ(r.result.text, "A");
}

TEST_F(QwenContinuationTest, EosFallbackCannotAppendAnotherEos) {
  config_.model_config.qwen3_asr.decoder = dir_ + "/dual_eos.onnx";
  OfflineRecognizerQwen3ASRImpl impl(config_);
  auto r = Run(impl, {}, "", 512, 3);
  EXPECT_EQ(r.stop_reason, Qwen3ASRStopReason::kEos);
  EXPECT_EQ(r.generated_tokens, 0);
  EXPECT_EQ(r.decoder_calls, 1);
  EXPECT_TRUE(r.raw_output_ids.empty());
  EXPECT_TRUE(r.result.text.empty());
}

TEST_F(QwenContinuationTest, AlternateEosEndsSuffixAtCapacity) {
  config_.model_config.qwen3_asr.decoder = dir_ + "/alt_observe.onnx";
  OfflineRecognizerQwen3ASRImpl impl(config_);
  auto r = Run(impl, {32, 33}, "", 512, 4);
  EXPECT_EQ(r.stop_reason, Qwen3ASRStopReason::kEos);
  EXPECT_EQ(r.generated_tokens, 2);
  EXPECT_EQ(r.decoder_calls, 3);
  EXPECT_EQ(r.raw_output_ids, (std::vector<int64_t>{32, 33, 34, 35}));
  auto one = Run(impl, {34}, "", 512, 3);
  auto boundary = Run(impl, {34}, "", one.prompt_tokens + 1, 2);
  EXPECT_EQ(boundary.stop_reason, Qwen3ASRStopReason::kEos);
  EXPECT_EQ(boundary.generated_tokens, 1);
  EXPECT_EQ(boundary.raw_output_ids, (std::vector<int64_t>{34, 35}));
}

TEST_F(QwenContinuationTest, LegacyAlternateEosMatchesUpstream) {
  config_.model_config.qwen3_asr.decoder = dir_ + "/alt_eos.onnx";
  OfflineRecognizerQwen3ASRImpl impl(config_);
  auto s = impl.CreateStream();
  std::vector<float> pcm(32000, 0.1f);
  s->AcceptWaveform(16000, pcm.data(), pcm.size());
  s->SetOption("max_new_tokens", "3");
  auto r = impl.DecodeWithPrefix(s.get(), {{}, false});
  EXPECT_EQ(r.stop_reason, Qwen3ASRStopReason::kEos);
  EXPECT_EQ(r.generated_tokens, 1);
  EXPECT_EQ(r.raw_output_ids, (std::vector<int64_t>{32}));
  EXPECT_EQ(r.result.text, "A");

  auto offline = impl.CreateStream();
  offline->AcceptWaveform(16000, pcm.data(), pcm.size());
  offline->SetOption("max_new_tokens", "3");
  auto *ptr = offline.get();
  impl.DecodeStreams(&ptr, 1);
  EXPECT_EQ(offline->GetResult().text, "A");
  EXPECT_EQ(offline->GetResult().tokens, (std::vector<std::string>{"A"}));
}

TEST_F(QwenContinuationTest, LegacyFallbackRejectsEitherSecondEos) {
  for (const char *name : {"dual_eos", "dual_alt_eos"}) {
    config_.model_config.qwen3_asr.decoder = dir_ + "/" + name + ".onnx";
    OfflineRecognizerQwen3ASRImpl impl(config_);
    auto s = impl.CreateStream();
    std::vector<float> pcm(32000, 0.1f);
    s->AcceptWaveform(16000, pcm.data(), pcm.size());
    s->SetOption("max_new_tokens", "3");
    auto r = impl.DecodeWithPrefix(s.get(), {{}, false});
    EXPECT_EQ(r.stop_reason, Qwen3ASRStopReason::kEos);
    EXPECT_EQ(r.decoder_calls, 1);
    EXPECT_EQ(r.generated_tokens, 0);
    EXPECT_TRUE(r.raw_output_ids.empty());
    EXPECT_TRUE(r.result.text.empty());
    EXPECT_TRUE(r.result.tokens.empty());

    auto strict = Run(impl, {}, "", 512, 3);
    EXPECT_EQ(strict.stop_reason, Qwen3ASRStopReason::kEos);
    EXPECT_EQ(strict.generated_tokens, 0);
    EXPECT_TRUE(strict.raw_output_ids.empty());
  }
}

TEST_F(QwenContinuationTest, ExactCapacityKeepsAudioAndPrefix) {
  OfflineRecognizerQwen3ASRImpl impl(config_);
  for (const auto &language : {std::string(), std::string("Chinese")}) {
    auto r = Run(impl, {32, 33}, language);
    ASSERT_GT(r.prompt_tokens, 2);
    EXPECT_EQ(r.prompt_tokens, Run(impl, {}, language).prompt_tokens + 2);
    EXPECT_EQ(Run(impl, {32, 33}, language, r.prompt_tokens + 1).stop_reason,
              Qwen3ASRStopReason::kEos);
    auto fail = Run(impl, {32, 33}, language, r.prompt_tokens);
    EXPECT_EQ(fail.stop_reason, Qwen3ASRStopReason::kContextLimit);
    EXPECT_EQ(fail.prompt_tokens, r.prompt_tokens);
    EXPECT_EQ(fail.generated_tokens, 0);
  }
}

TEST_F(QwenContinuationTest, FullPromptPositionsFreshKvAndTwoNewTokens) {
  config_.model_config.qwen3_asr.decoder = dir_ + "/observe.onnx";
  OfflineRecognizerQwen3ASRImpl impl(config_);
  for (int i = 0; i < 2; ++i) {
    auto r = Run(impl, {32, 33});
    EXPECT_EQ(r.stop_reason, Qwen3ASRStopReason::kEos);
    EXPECT_EQ(r.generated_tokens, 2);
    EXPECT_EQ(r.decoder_calls, 3);
    EXPECT_GT(r.encoder_seconds, 0);
    EXPECT_GT(r.decoder_seconds, 0);
    EXPECT_EQ(r.raw_output_ids, (std::vector<int64_t>{32, 33, 34, 35}));
    EXPECT_EQ(r.result.text, "ABCD");
  }
  EXPECT_EQ(Run(impl, {32, 33}, "", 512, 1).stop_reason,
            Qwen3ASRStopReason::kTokenLimit);
  auto n = Run(impl, {32, 33}).prompt_tokens;
  EXPECT_EQ(Run(impl, {32, 33}, "", n + 1).stop_reason,
            Qwen3ASRStopReason::kContextLimit);
  auto full = Run(impl, {32, 33}, "", n + 1, 2);
  EXPECT_EQ(full.stop_reason, Qwen3ASRStopReason::kContextLimit);
  EXPECT_EQ(full.generated_tokens, 1);
  EXPECT_EQ(full.raw_output_ids, (std::vector<int64_t>{32, 33, 34}));
  // With one available position a new D followed by EOS is still valid:
  // the final cache slot can be used to confirm EOS, but not append more text.
  auto one = Run(impl, {34});
  auto eos = Run(impl, {34}, "", one.prompt_tokens + 1, 2);
  EXPECT_EQ(eos.stop_reason, Qwen3ASRStopReason::kEos);
  EXPECT_EQ(eos.generated_tokens, 1);
  EXPECT_EQ(eos.result.text, "CD");
}

TEST_F(QwenContinuationTest, RepetitionAcrossPrefixBoundary) {
  config_.model_config.qwen3_asr.decoder = dir_ + "/repeat.onnx";
  OfflineRecognizerQwen3ASRImpl impl(config_);
  auto r = Run(impl, std::vector<int64_t>(63, 32));
  EXPECT_EQ(r.stop_reason, Qwen3ASRStopReason::kRepetitionStopped);
  EXPECT_EQ(r.generated_tokens, 1);
  EXPECT_EQ(r.raw_output_ids.size(), 64);
  config_.model_config.qwen3_asr.decoder = dir_ + "/eos.onnx";
  OfflineRecognizerQwen3ASRImpl eos(config_);
  EXPECT_EQ(Run(eos, std::vector<int64_t>(64, 32)).stop_reason,
            Qwen3ASRStopReason::kEos);
}

TEST_F(QwenContinuationTest, SilentAndShortInputClearPrefix) {
  config_.model_config.qwen3_asr.conv_frontend = dir_ + "/silence.onnx";
  OfflineRecognizerQwen3ASRImpl impl(config_);
  auto r = Run(impl, {32, 33});
  EXPECT_EQ(r.stop_reason, Qwen3ASRStopReason::kNoSpeech);
  EXPECT_TRUE(r.raw_output_ids.empty());
  EXPECT_TRUE(r.result.text.empty());
  auto s = impl.CreateStream();
  float sample = 0;
  s->AcceptWaveform(16000, &sample, 1);
  r = impl.DecodeWithPrefix(s.get(), {{32, 33}, true});
  EXPECT_EQ(r.stop_reason, Qwen3ASRStopReason::kInsufficientFrames);
  EXPECT_TRUE(r.raw_output_ids.empty());
}

TEST_F(QwenContinuationTest, ExplicitEmptyHotwordsDisablesInheritance) {
  config_.model_config.qwen3_asr.hotwords = "Artificial,Intelligence";
  OfflineRecognizerQwen3ASRImpl impl(config_);
  auto inherited = Run(impl, {32});
  auto s = impl.CreateStream();
  std::vector<float> pcm(32000, 0.1f);
  s->AcceptWaveform(16000, pcm.data(), pcm.size());
  s->SetOption("hotwords", "");
  auto r = impl.DecodeWithPrefix(s.get(), {{32}, true});
  EXPECT_LT(r.prompt_tokens, inherited.prompt_tokens);
  EXPECT_EQ(r.result.text, "A");
}

TEST_F(QwenContinuationTest, StrictDigitalSilenceSkipsBiasedEncoder) {
  // The fixture encoder deliberately emits nonzero features even for silence.
  // Silence must be recognized in the audio frontend, not inferred from a
  // trained encoder's biased output.
  OfflineRecognizerQwen3ASRImpl impl(config_);
  auto s = impl.CreateStream();
  std::vector<float> pcm(32000, 0);
  s->AcceptWaveform(16000, pcm.data(), pcm.size());
  auto r = impl.DecodeWithPrefix(s.get(), {{32, 33}, true});
  EXPECT_EQ(r.stop_reason, Qwen3ASRStopReason::kNoSpeech);
  EXPECT_TRUE(r.raw_output_ids.empty());
  EXPECT_TRUE(r.result.text.empty());
  EXPECT_EQ(r.decoder_calls, 0);
}

TEST_F(QwenContinuationTest, StreamingRejectsTokenizerControls) {
  config_.model_config.qwen3_asr.tokenizer = dir_ + "/tokenizer-controls";
  Qwen3ASRSimulatedStreamingRecognizer recognizer(config_);
  for (const char *control : {"<digits>", "<nodigits>", "<filler>",
                              "<nofiller>", "<verbatim>", "<noverbatim>",
                              "[[custom_control]]", "[[custom control]]",
                              "[[custom,control]]", "[[custom , control]]"}) {
    SCOPED_TRACE(control);
    const std::string hotwords = std::string("before") + control + "after";
    Qwen3ASRSimulatedStreamingOptions options;
    options.hotwords = hotwords;
    EXPECT_THROW(recognizer.CreateStream(options), std::invalid_argument);
    config_.model_config.qwen3_asr.hotwords = hotwords;
    EXPECT_THROW(
        std::make_unique<Qwen3ASRSimulatedStreamingRecognizer>(config_),
        std::invalid_argument);
  }
  config_.model_config.qwen3_asr.hotwords = "plain<literal>hotword";
  EXPECT_NO_THROW(
      std::make_unique<Qwen3ASRSimulatedStreamingRecognizer>(config_));
  Qwen3ASRSimulatedStreamingOptions options;
  options.hotwords = "plain<literal>hotword";
  EXPECT_NO_THROW(recognizer.CreateStream(options));
}

TEST_F(QwenContinuationTest, StrictEmptyVocabularyIsDecodeError) {
  for (const char *name : {"zero_vocab_prefill", "zero_vocab_step"}) {
    SCOPED_TRACE(name);
    config_.model_config.qwen3_asr.decoder = dir_ + "/" + name + ".onnx";
    OfflineRecognizerQwen3ASRImpl impl(config_);
    const auto result = Run(impl, {});
    EXPECT_EQ(result.stop_reason, Qwen3ASRStopReason::kDecodeError);
    EXPECT_EQ(std::count(result.raw_output_ids.begin(),
                         result.raw_output_ids.end(), 0), 0);
    Qwen3ASRSimulatedStreamingRecognizer recognizer(config_);
    auto stream = recognizer.CreateStream();
    std::vector<float> pcm(32000, 0.1f);
    const auto out = stream->AcceptWaveform(pcm.data(), pcm.size());
    EXPECT_EQ(out.status, Qwen3ASRStreamingStatus::kDecodeError);
    EXPECT_TRUE(out.updates.empty());
    EXPECT_EQ(out.processed_samples, 0);
    const auto final = stream->Finish();
    EXPECT_EQ(final.status, Qwen3ASRStreamingStatus::kDecodeError);
    EXPECT_TRUE(final.updates.empty());
  }
}

TEST_F(QwenContinuationTest, ControlDefaultsKeepBudgetAndLegacyOverrides) {
  config_.model_config.qwen3_asr.hotwords = "plain";
  config_.model_config.qwen3_asr.tokenizer = dir_ + "/tokenizer-baseline";
  OfflineRecognizerQwen3ASRImpl plain(config_);
  const auto without_controls = Run(plain, {32});
  config_.model_config.qwen3_asr.tokenizer = dir_ + "/tokenizer-controls";
  OfflineRecognizerQwen3ASRImpl controlled(config_);
  const auto with_controls = Run(controlled, {32});
  EXPECT_EQ(with_controls.prompt_tokens, without_controls.prompt_tokens + 3);
  EXPECT_EQ(with_controls.stop_reason, Qwen3ASRStopReason::kEos);
  EXPECT_EQ(Run(controlled, {32}, "", with_controls.prompt_tokens).stop_reason,
            Qwen3ASRStopReason::kContextLimit);
  EXPECT_EQ(Run(controlled, {32}, "", with_controls.prompt_tokens + 1)
                .stop_reason,
            Qwen3ASRStopReason::kEos);

  auto stream = controlled.CreateStream();
  std::vector<float> pcm(32000, 0.1f);
  stream->AcceptWaveform(16000, pcm.data(), pcm.size());
  stream->SetOption("hotwords", "<digits><filler><noverbatim>plain");
  const auto ordinary = controlled.DecodeWithPrefix(stream.get(), {{}, false});
  EXPECT_EQ(ordinary.stop_reason, Qwen3ASRStopReason::kEos);
  EXPECT_EQ(ordinary.prompt_tokens, with_controls.prompt_tokens - 1);
  EXPECT_EQ(ordinary.result.text, "A");
  auto *ptr = stream.get();
  controlled.DecodeStreams(&ptr, 1);
  EXPECT_EQ(stream->GetResult().text, ordinary.result.text);
  EXPECT_EQ(stream->GetResult().tokens, ordinary.result.tokens);
}

TEST_F(QwenContinuationTest, MalformedFrontendIsAFailure) {
  for (const char *name : {"malformed", "empty"}) {
    config_.model_config.qwen3_asr.conv_frontend = dir_ + "/" + name + ".onnx";
    OfflineRecognizerQwen3ASRImpl impl(config_);
    EXPECT_EQ(Run(impl, {32, 33}).stop_reason,
              Qwen3ASRStopReason::kDecodeError);
    Qwen3ASRSimulatedStreamingRecognizer recognizer(config_);
    auto stream = recognizer.CreateStream();
    std::vector<float> pcm(32000, 0.1f);
    auto out = stream->AcceptWaveform(pcm.data(), pcm.size());
    EXPECT_EQ(out.status, Qwen3ASRStreamingStatus::kDecodeError);
    EXPECT_TRUE(out.updates.empty());
    EXPECT_EQ(out.processed_samples, 0);
    EXPECT_TRUE(stream->Finish().updates.empty());
  }
}

TEST_F(QwenContinuationTest, StreamOutlivesRecognizerAndOptionsAreImmutable) {
  auto recognizer =
      std::make_unique<Qwen3ASRSimulatedStreamingRecognizer>(config_);
  Qwen3ASRSimulatedStreamingOptions opt;
  opt.language = "English";
  auto a = recognizer->CreateStream(opt);
  opt.language = "Chinese";
  auto b = recognizer->CreateStream(opt);
  opt.language = "invalid";
  EXPECT_THROW(recognizer->CreateStream(opt), std::invalid_argument);
  opt.language = "";
  opt.hotwords = std::string(16385, 'x');
  EXPECT_THROW(recognizer->CreateStream(opt), std::invalid_argument);
  opt.hotwords = "\xff";
  EXPECT_THROW(recognizer->CreateStream(opt), std::invalid_argument);
  recognizer.reset();
  std::vector<float> pcm(32000, 0.1f);
  EXPECT_EQ(a->AcceptWaveform(pcm.data(), pcm.size()).status,
            Qwen3ASRStreamingStatus::kOk);
  EXPECT_EQ(b->AcceptWaveform(pcm.data(), 17).status,
            Qwen3ASRStreamingStatus::kOk);
  auto ra = a->Finish();
  auto rb = b->Finish();
  ASSERT_EQ(ra.updates.size(), 1);
  ASSERT_EQ(rb.updates.size(), 1);
  EXPECT_EQ(ra.updates[0].result.lang, "English");
  // Too-short audio deliberately clears the result and language.
  EXPECT_TRUE(rb.updates[0].result.text.empty());
  a->Reset();
  EXPECT_TRUE(a->GetResult().result.text.empty());
}

TEST(QwenRealContinuation, ChineseAndEnglishAllLogits) {
  const char *root = std::getenv("QWEN3_TEST_RESOURCE_ROOT");
  const char *zh = std::getenv("QWEN3_TEST_ZH_WAV");
  const char *en = std::getenv("QWEN3_TEST_EN_WAV");
  if (!root || !zh || !en) {
    GTEST_SKIP() << "Optional real-model integration";
  }
  std::string dir(root);
  const bool int8 = std::getenv("QWEN3_TEST_INT8") != nullptr;
  std::string suffix = int8 ? ".int8.onnx" : ".onnx";
  OfflineRecognizerConfig c;
  auto &q = c.model_config.qwen3_asr;
  q.conv_frontend = dir + "/exports/all/conv_frontend.onnx";
  q.encoder = dir + "/exports/all/encoder" + suffix;
  q.decoder = dir + "/exports/all/decoder" + suffix;
  q.tokenizer = dir + "/checkpoint/5eb144179a02acc5e5ba31e748d22b0cf3e303b0";
  c.model_config.num_threads = 4;
  OfflineRecognizerQwen3ASRImpl impl(c);
  for (const char *wav : {zh, en}) {
    int32_t rate = 0;
    bool ok = false;
    auto pcm = ReadWave(wav, &rate, &ok);
    ASSERT_TRUE(ok);
    ASSERT_EQ(rate, 16000);
    ASSERT_GT(pcm.size(), 96000);
    auto early = impl.CreateStream();
    early->AcceptWaveform(16000, pcm.data(), 64000);
    auto partial = impl.DecodeWithPrefix(early.get(), {{}, true});
    ASSERT_EQ(partial.stop_reason, Qwen3ASRStopReason::kEos);
    auto prefix =
        MakeQwen3ASRPrefix(partial.raw_output_ids, 2, 2, 5, impl.Tokenizer());
    ASSERT_FALSE(prefix.empty());
    auto s = impl.CreateStream();
    s->AcceptWaveform(16000, pcm.data(), pcm.size());
    auto r = impl.DecodeWithPrefix(s.get(), {prefix, true});
    EXPECT_EQ(r.stop_reason, Qwen3ASRStopReason::kEos);
    EXPECT_GE(r.generated_tokens, 2);
    ASSERT_GE(r.raw_output_ids.size(), prefix.size());
    EXPECT_TRUE(
        std::equal(prefix.begin(), prefix.end(), r.raw_output_ids.begin()));
    EXPECT_FALSE(r.result.text.empty());
    auto empty = impl.CreateStream();
    empty->AcceptWaveform(16000, pcm.data(), pcm.size());
    auto strict = impl.DecodeWithPrefix(empty.get(), {{}, true});
    auto legacy = impl.CreateStream();
    legacy->AcceptWaveform(16000, pcm.data(), pcm.size());
    auto *ptr = legacy.get();
    impl.DecodeStreams(&ptr, 1);
    EXPECT_EQ(strict.result.text, legacy->GetResult().text);
    EXPECT_EQ(strict.result.tokens, legacy->GetResult().tokens);
  }
}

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

}  // namespace sherpa_onnx
