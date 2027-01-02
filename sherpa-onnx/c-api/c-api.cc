// sherpa-onnx/c-api/c-api.cc
//
// Copyright (c)  2023  Xiaomi Corporation

#include "sherpa-onnx/c-api/c-api.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "nlohmann/json.hpp"

#if __OHOS__
#include "rawfile/raw_file_manager.h"
#endif

#include "sherpa-onnx/csrc/audio-tagging.h"
#include "sherpa-onnx/csrc/circular-buffer.h"
#include "sherpa-onnx/csrc/display.h"
#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/forced-aligner.h"
#include "sherpa-onnx/csrc/keyword-spotter.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/offline-diacritization.h"
#include "sherpa-onnx/csrc/offline-machine-translation.h"
#include "sherpa-onnx/csrc/offline-punctuation.h"
#include "sherpa-onnx/csrc/offline-recognizer.h"
#include "sherpa-onnx/csrc/offline-source-separation.h"
#include "sherpa-onnx/csrc/offline-speech-denoiser.h"
#include "sherpa-onnx/csrc/online-punctuation.h"
#include "sherpa-onnx/csrc/online-recognizer.h"
#include "sherpa-onnx/csrc/online-speech-denoiser.h"
#include "sherpa-onnx/csrc/resample.h"
#include "sherpa-onnx/csrc/speaker-embedding-extractor.h"
#include "sherpa-onnx/csrc/speaker-embedding-manager.h"
#include "sherpa-onnx/csrc/spoken-language-identification.h"
#include "sherpa-onnx/csrc/text-utils.h"
#include "sherpa-onnx/csrc/version.h"
#include "sherpa-onnx/csrc/voice-activity-detector.h"
#include "sherpa-onnx/csrc/wave-reader.h"
#include "sherpa-onnx/csrc/wave-writer.h"

#if SHERPA_ONNX_ENABLE_TTS == 1
#include "sherpa-onnx/csrc/offline-tts.h"
#endif

#if SHERPA_ONNX_ENABLE_SPEAKER_DIARIZATION
#include "sherpa-onnx/csrc/offline-speaker-diarization.h"
#include "sherpa-onnx/csrc/online-speaker-diarization.h"
#endif

#define SHERPA_ONNX_OR(x, y) (x ? x : y)

// Copy a std::string to a new C string; the caller must delete[] it.
static char *CopyString(const std::string &s) {
  char *ans = new char[s.size() + 1];
  std::copy(s.begin(), s.end(), ans);
  ans[s.size()] = 0;
  return ans;
}

const char *SherpaOnnxGetVersionStr() { return sherpa_onnx::GetVersionStr(); }
const char *SherpaOnnxGetGitSha1() { return sherpa_onnx::GetGitSha1(); }
const char *SherpaOnnxGetGitDate() { return sherpa_onnx::GetGitDate(); }
const char *SherpaOnnxGetOnnxruntimeVersionStr() {
  return sherpa_onnx::GetOnnxruntimeVersionStr();
}

// On WASM builds, multi-threading is not supported. Clamp num_threads to 1.
static int32_t GetNumThreads(int32_t num_threads) {
  int32_t n = SHERPA_ONNX_OR(num_threads, 1);
#if SHERPA_ONNX_ENABLE_WASM
  if (n > 1) {
    SHERPA_ONNX_LOGE(
        "WASM does not support multi-threading. "
        "Changing num_threads from %d to 1.",
        n);
    n = 1;
  }
#endif
  return n;
}

struct SherpaOnnxOnlineRecognizer {
  std::unique_ptr<sherpa_onnx::OnlineRecognizer> impl;
};

struct SherpaOnnxOnlineStream {
  std::unique_ptr<sherpa_onnx::OnlineStream> impl;
  explicit SherpaOnnxOnlineStream(std::unique_ptr<sherpa_onnx::OnlineStream> p)
      : impl(std::move(p)) {}
};

struct SherpaOnnxDisplay {
  std::unique_ptr<sherpa_onnx::Display> impl;
};

static sherpa_onnx::OnlineRecognizerConfig GetOnlineRecognizerConfig(
    const SherpaOnnxOnlineRecognizerConfig *config) {
  sherpa_onnx::OnlineRecognizerConfig recognizer_config;

  recognizer_config.feat_config.sampling_rate =
      SHERPA_ONNX_OR(config->feat_config.sample_rate, 16000);
  recognizer_config.feat_config.feature_dim =
      SHERPA_ONNX_OR(config->feat_config.feature_dim, 80);

  recognizer_config.model_config.transducer.encoder =
      SHERPA_ONNX_OR(config->model_config.transducer.encoder, "");

  recognizer_config.model_config.transducer.decoder =
      SHERPA_ONNX_OR(config->model_config.transducer.decoder, "");

  recognizer_config.model_config.transducer.joiner =
      SHERPA_ONNX_OR(config->model_config.transducer.joiner, "");

  recognizer_config.model_config.paraformer.encoder =
      SHERPA_ONNX_OR(config->model_config.paraformer.encoder, "");

  recognizer_config.model_config.paraformer.decoder =
      SHERPA_ONNX_OR(config->model_config.paraformer.decoder, "");

  recognizer_config.model_config.zipformer2_ctc.model =
      SHERPA_ONNX_OR(config->model_config.zipformer2_ctc.model, "");

  recognizer_config.model_config.tokens =
      SHERPA_ONNX_OR(config->model_config.tokens, "");

  recognizer_config.model_config.num_threads =
      GetNumThreads(config->model_config.num_threads);

  recognizer_config.model_config.provider_config.provider =
      SHERPA_ONNX_OR(config->model_config.provider, "cpu");

  if (recognizer_config.model_config.provider_config.provider.empty()) {
    recognizer_config.model_config.provider_config.provider = "cpu";
  }

  recognizer_config.model_config.debug = config->model_config.debug;

  recognizer_config.model_config.model_type =
      SHERPA_ONNX_OR(config->model_config.model_type, "");

  recognizer_config.model_config.modeling_unit =
      SHERPA_ONNX_OR(config->model_config.modeling_unit, "cjkchar");

  if (recognizer_config.model_config.modeling_unit.empty()) {
    recognizer_config.model_config.modeling_unit = "cjkchar";
  }

  recognizer_config.model_config.bpe_vocab =
      SHERPA_ONNX_OR(config->model_config.bpe_vocab, "");

  if (config->model_config.tokens_buf &&
      config->model_config.tokens_buf_size > 0) {
    recognizer_config.model_config.tokens_buf = std::string(
        config->model_config.tokens_buf, config->model_config.tokens_buf_size);
  }

  recognizer_config.model_config.nemo_ctc.model =
      SHERPA_ONNX_OR(config->model_config.nemo_ctc.model, "");

  recognizer_config.model_config.t_one_ctc.model =
      SHERPA_ONNX_OR(config->model_config.t_one_ctc.model, "");

  recognizer_config.model_config.kaldi.model_dir =
      SHERPA_ONNX_OR(config->model_config.kaldi.model_dir, "");

  recognizer_config.decoding_method =
      SHERPA_ONNX_OR(config->decoding_method, "greedy_search");
  if (recognizer_config.decoding_method.empty()) {
    recognizer_config.decoding_method = "greedy_search";
  }

  recognizer_config.max_active_paths =
      SHERPA_ONNX_OR(config->max_active_paths, 4);

  recognizer_config.enable_endpoint =
      SHERPA_ONNX_OR(config->enable_endpoint, 0);

  recognizer_config.endpoint_config.rule1.min_trailing_silence =
      SHERPA_ONNX_OR(config->rule1_min_trailing_silence, 2.4);

  recognizer_config.endpoint_config.rule2.min_trailing_silence =
      SHERPA_ONNX_OR(config->rule2_min_trailing_silence, 1.2);

  recognizer_config.endpoint_config.rule3.min_utterance_length =
      SHERPA_ONNX_OR(config->rule3_min_utterance_length, 20);

  recognizer_config.hotwords_file = SHERPA_ONNX_OR(config->hotwords_file, "");
  recognizer_config.hotwords_score =
      SHERPA_ONNX_OR(config->hotwords_score, 1.5);
  if (config->hotwords_buf && config->hotwords_buf_size > 0) {
    recognizer_config.hotwords_buf =
        std::string(config->hotwords_buf, config->hotwords_buf_size);
  }

  recognizer_config.blank_penalty = config->blank_penalty;

  recognizer_config.ctc_fst_decoder_config.graph =
      SHERPA_ONNX_OR(config->ctc_fst_decoder_config.graph, "");
  recognizer_config.ctc_fst_decoder_config.max_active =
      SHERPA_ONNX_OR(config->ctc_fst_decoder_config.max_active, 3000);

  recognizer_config.rule_fsts = SHERPA_ONNX_OR(config->rule_fsts, "");
  recognizer_config.rule_fars = SHERPA_ONNX_OR(config->rule_fars, "");

  recognizer_config.hr.lexicon = SHERPA_ONNX_OR(config->hr.lexicon, "");
  recognizer_config.hr.rule_fsts = SHERPA_ONNX_OR(config->hr.rule_fsts, "");

  if (config->model_config.debug) {
#if __OHOS__
    auto str_vec = sherpa_onnx::SplitString(recognizer_config.ToString(), 128);
    for (const auto &s : str_vec) {
      SHERPA_ONNX_LOGE("%{public}s\n", s.c_str());
      SHERPA_ONNX_LOGE("%s\n", s.c_str());
    }
#else
    SHERPA_ONNX_LOGE("%s", recognizer_config.ToString().c_str());
#endif
  }

  return recognizer_config;
}

const SherpaOnnxOnlineRecognizer *SherpaOnnxCreateOnlineRecognizer(
    const SherpaOnnxOnlineRecognizerConfig *config) {
  sherpa_onnx::OnlineRecognizerConfig recognizer_config =
      GetOnlineRecognizerConfig(config);

  if (!recognizer_config.Validate()) {
    SHERPA_ONNX_LOGE("Errors in config!");
    return nullptr;
  }

  SherpaOnnxOnlineRecognizer *recognizer = new SherpaOnnxOnlineRecognizer;

  try {
    recognizer->impl =
        std::make_unique<sherpa_onnx::OnlineRecognizer>(recognizer_config);
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to create OnlineRecognizer: %s", e.what());
    delete recognizer;
    return nullptr;
  }

  return recognizer;
}

void SherpaOnnxDestroyOnlineRecognizer(
    const SherpaOnnxOnlineRecognizer *recognizer) {
  if (!recognizer) return;
  delete recognizer;
}

const SherpaOnnxOnlineStream *SherpaOnnxCreateOnlineStream(
    const SherpaOnnxOnlineRecognizer *recognizer) {
  if (!recognizer) return nullptr;
  SherpaOnnxOnlineStream *stream =
      new SherpaOnnxOnlineStream(recognizer->impl->CreateStream());
  return stream;
}

const SherpaOnnxOnlineStream *SherpaOnnxCreateOnlineStreamWithHotwords(
    const SherpaOnnxOnlineRecognizer *recognizer, const char *hotwords) {
  if (!recognizer) return nullptr;
  try {
    SherpaOnnxOnlineStream *stream =
        new SherpaOnnxOnlineStream(recognizer->impl->CreateStream(hotwords));
    return stream;
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to create an online stream with hotwords: %s",
                     e.what());
    return nullptr;
  }
}

void SherpaOnnxDestroyOnlineStream(const SherpaOnnxOnlineStream *stream) {
  if (!stream) return;
  delete stream;
}

void SherpaOnnxOnlineStreamAcceptWaveform(const SherpaOnnxOnlineStream *stream,
                                          int32_t sample_rate,
                                          const float *samples, int32_t n) try {
  if (stream) {
    stream->impl->AcceptWaveform(sample_rate, samples, n);
  }
} catch (const std::exception &error) {
  SHERPA_ONNX_LOGE("%s", error.what());
}

int32_t SherpaOnnxIsOnlineStreamReady(
    const SherpaOnnxOnlineRecognizer *recognizer,
    const SherpaOnnxOnlineStream *stream) {
  if (!recognizer || !stream) return 0;
  return recognizer->impl->IsReady(stream->impl.get());
}

void SherpaOnnxDecodeOnlineStream(const SherpaOnnxOnlineRecognizer *recognizer,
                                  const SherpaOnnxOnlineStream *stream) {
  if (!recognizer || !stream) return;
  recognizer->impl->DecodeStream(stream->impl.get());
}

void SherpaOnnxDecodeMultipleOnlineStreams(
    const SherpaOnnxOnlineRecognizer *recognizer,
    const SherpaOnnxOnlineStream **streams, int32_t n) {
  if (!recognizer || !streams) return;
  std::vector<sherpa_onnx::OnlineStream *> ss(n);
  for (int32_t i = 0; i != n; ++i) {
    ss[i] = streams[i]->impl.get();
  }
  recognizer->impl->DecodeStreams(ss.data(), n);
}

const SherpaOnnxOnlineRecognizerResult *SherpaOnnxGetOnlineStreamResult(
    const SherpaOnnxOnlineRecognizer *recognizer,
    const SherpaOnnxOnlineStream *stream) {
  if (!recognizer || !stream) return nullptr;
  sherpa_onnx::OnlineRecognizerResult result =
      recognizer->impl->GetResult(stream->impl.get());
  const auto &text = result.text;

  auto r = new SherpaOnnxOnlineRecognizerResult;
  memset(r, 0, sizeof(SherpaOnnxOnlineRecognizerResult));

  // copy text
  r->text = CopyString(text);

  // copy json
  std::string json = result.AsJsonString();
  r->json = CopyString(json);

  // copy tokens
  auto count = result.tokens.size();
  if (count > 0) {
    size_t total_length = 0;
    for (const auto &token : result.tokens) {
      // +1 for the null character at the end of each token
      total_length += token.size() + 1;
    }

    r->count = count;
    // Each word ends with nullptr
    char *tokens = new char[total_length]{};
    char **tokens_temp = new char *[r->count];
    int32_t pos = 0;
    for (int32_t i = 0; i < r->count; ++i) {
      tokens_temp[i] = tokens + pos;
      memcpy(tokens + pos, result.tokens[i].c_str(), result.tokens[i].size());
      // +1 to move past the null character
      pos += result.tokens[i].size() + 1;
    }
    r->tokens_arr = tokens_temp;

    if (!result.timestamps.empty() && result.timestamps.size() == r->count) {
      r->timestamps = new float[r->count];
      std::copy(result.timestamps.begin(), result.timestamps.end(),
                r->timestamps);
    } else {
      r->timestamps = nullptr;
    }

    r->tokens = tokens;
  } else {
    r->count = 0;
    r->timestamps = nullptr;
    r->tokens = nullptr;
    r->tokens_arr = nullptr;
  }

  return r;
}

void SherpaOnnxDestroyOnlineRecognizerResult(
    const SherpaOnnxOnlineRecognizerResult *r) {
  if (r) {
    delete[] r->text;
    delete[] r->json;
    delete[] r->tokens;
    delete[] r->tokens_arr;
    delete[] r->timestamps;
    delete r;
  }
}

const char *SherpaOnnxGetOnlineStreamResultAsJson(
    const SherpaOnnxOnlineRecognizer *recognizer,
    const SherpaOnnxOnlineStream *stream) {
  sherpa_onnx::OnlineRecognizerResult result =
      recognizer->impl->GetResult(stream->impl.get());
  std::string json = result.AsJsonString();
  return CopyString(json);
}

void SherpaOnnxDestroyOnlineStreamResultJson(const char *s) {
  if (!s) return;
  delete[] s;
}

void SherpaOnnxOnlineStreamReset(const SherpaOnnxOnlineRecognizer *recognizer,
                                 const SherpaOnnxOnlineStream *stream) {
  if (!recognizer || !stream) return;
  recognizer->impl->Reset(stream->impl.get());
}

void SherpaOnnxOnlineStreamInputFinished(
    const SherpaOnnxOnlineStream *stream) try {
  if (stream) {
    stream->impl->InputFinished();
  }
} catch (const std::exception &error) {
  SHERPA_ONNX_LOGE("%s", error.what());
}

void SherpaOnnxOnlineStreamSetOption(const SherpaOnnxOnlineStream *stream,
                                     const char *key, const char *value) {
  if (!stream || !key || !value) return;
  stream->impl->SetOption(key, value);
}

const char *SherpaOnnxOnlineStreamGetOption(
    const SherpaOnnxOnlineStream *stream, const char *key) {
  if (!stream || !key) return nullptr;
  return stream->impl->GetOption(key).c_str();
}

int32_t SherpaOnnxOnlineStreamHasOption(const SherpaOnnxOnlineStream *stream,
                                        const char *key) {
  if (!stream || !key) return 0;
  return stream->impl->HasOption(key);
}

int32_t SherpaOnnxOnlineStreamIsEndpoint(
    const SherpaOnnxOnlineRecognizer *recognizer,
    const SherpaOnnxOnlineStream *stream) {
  if (!recognizer || !stream) return 0;
  return recognizer->impl->IsEndpoint(stream->impl.get());
}

const SherpaOnnxDisplay *SherpaOnnxCreateDisplay(int32_t max_word_per_line) {
  SherpaOnnxDisplay *ans = new SherpaOnnxDisplay;
  ans->impl = std::make_unique<sherpa_onnx::Display>(max_word_per_line);
  return ans;
}

void SherpaOnnxDestroyDisplay(const SherpaOnnxDisplay *display) {
  if (!display) return;
  delete display;
}

void SherpaOnnxPrint(const SherpaOnnxDisplay *display, int32_t idx,
                     const char *s) {
  display->impl->Print(idx, s);
}

// ============================================================
// For offline ASR (i.e., non-streaming ASR)
// ============================================================
//
struct SherpaOnnxOfflineRecognizer {
  std::unique_ptr<sherpa_onnx::OfflineRecognizer> impl;
};

struct SherpaOnnxOfflineStream {
  std::unique_ptr<sherpa_onnx::OfflineStream> impl;
  explicit SherpaOnnxOfflineStream(
      std::unique_ptr<sherpa_onnx::OfflineStream> p)
      : impl(std::move(p)) {}
};

static sherpa_onnx::OfflineRecognizerConfig GetOfflineRecognizerConfig(
    const SherpaOnnxOfflineRecognizerConfig *config) {
  sherpa_onnx::OfflineRecognizerConfig recognizer_config;

  recognizer_config.feat_config.sampling_rate =
      SHERPA_ONNX_OR(config->feat_config.sample_rate, 16000);

  recognizer_config.feat_config.feature_dim =
      SHERPA_ONNX_OR(config->feat_config.feature_dim, 80);

  recognizer_config.model_config.transducer.encoder_filename =
      SHERPA_ONNX_OR(config->model_config.transducer.encoder, "");

  recognizer_config.model_config.transducer.decoder_filename =
      SHERPA_ONNX_OR(config->model_config.transducer.decoder, "");

  recognizer_config.model_config.transducer.joiner_filename =
      SHERPA_ONNX_OR(config->model_config.transducer.joiner, "");

  recognizer_config.model_config.paraformer.model =
      SHERPA_ONNX_OR(config->model_config.paraformer.model, "");

  recognizer_config.model_config.nemo_ctc.model =
      SHERPA_ONNX_OR(config->model_config.nemo_ctc.model, "");

  recognizer_config.model_config.whisper.encoder =
      SHERPA_ONNX_OR(config->model_config.whisper.encoder, "");

  recognizer_config.model_config.whisper.decoder =
      SHERPA_ONNX_OR(config->model_config.whisper.decoder, "");

  recognizer_config.model_config.whisper.language =
      SHERPA_ONNX_OR(config->model_config.whisper.language, "");

  recognizer_config.model_config.whisper.task =
      SHERPA_ONNX_OR(config->model_config.whisper.task, "transcribe");
  if (recognizer_config.model_config.whisper.task.empty()) {
    recognizer_config.model_config.whisper.task = "transcribe";
  }

  recognizer_config.model_config.whisper.tail_paddings =
      SHERPA_ONNX_OR(config->model_config.whisper.tail_paddings, -1);

  recognizer_config.model_config.whisper.enable_token_timestamps =
      config->model_config.whisper.enable_token_timestamps;

  recognizer_config.model_config.whisper.enable_segment_timestamps =
      config->model_config.whisper.enable_segment_timestamps;

  recognizer_config.model_config.tdnn.model =
      SHERPA_ONNX_OR(config->model_config.tdnn.model, "");

  recognizer_config.model_config.tokens =
      SHERPA_ONNX_OR(config->model_config.tokens, "");

  recognizer_config.model_config.num_threads =
      GetNumThreads(config->model_config.num_threads);

  recognizer_config.model_config.debug = config->model_config.debug;

  recognizer_config.model_config.provider =
      SHERPA_ONNX_OR(config->model_config.provider, "cpu");
  if (recognizer_config.model_config.provider.empty()) {
    recognizer_config.model_config.provider = "cpu";
  }

  recognizer_config.model_config.model_type =
      SHERPA_ONNX_OR(config->model_config.model_type, "");

  recognizer_config.model_config.modeling_unit =
      SHERPA_ONNX_OR(config->model_config.modeling_unit, "cjkchar");

  if (recognizer_config.model_config.modeling_unit.empty()) {
    recognizer_config.model_config.modeling_unit = "cjkchar";
  }

  recognizer_config.model_config.bpe_vocab =
      SHERPA_ONNX_OR(config->model_config.bpe_vocab, "");

  recognizer_config.model_config.telespeech_ctc =
      SHERPA_ONNX_OR(config->model_config.telespeech_ctc, "");

  recognizer_config.model_config.sense_voice.model =
      SHERPA_ONNX_OR(config->model_config.sense_voice.model, "");

  recognizer_config.model_config.sense_voice.language =
      SHERPA_ONNX_OR(config->model_config.sense_voice.language, "");

  recognizer_config.model_config.sense_voice.use_itn =
      config->model_config.sense_voice.use_itn;

  recognizer_config.model_config.moonshine.preprocessor =
      SHERPA_ONNX_OR(config->model_config.moonshine.preprocessor, "");

  recognizer_config.model_config.moonshine.encoder =
      SHERPA_ONNX_OR(config->model_config.moonshine.encoder, "");

  recognizer_config.model_config.moonshine.uncached_decoder =
      SHERPA_ONNX_OR(config->model_config.moonshine.uncached_decoder, "");

  recognizer_config.model_config.moonshine.cached_decoder =
      SHERPA_ONNX_OR(config->model_config.moonshine.cached_decoder, "");

  recognizer_config.model_config.moonshine.merged_decoder =
      SHERPA_ONNX_OR(config->model_config.moonshine.merged_decoder, "");

  recognizer_config.model_config.fire_red_asr.encoder =
      SHERPA_ONNX_OR(config->model_config.fire_red_asr.encoder, "");

  recognizer_config.model_config.fire_red_asr.decoder =
      SHERPA_ONNX_OR(config->model_config.fire_red_asr.decoder, "");

  recognizer_config.model_config.dolphin.model =
      SHERPA_ONNX_OR(config->model_config.dolphin.model, "");

  recognizer_config.model_config.zipformer_ctc.model =
      SHERPA_ONNX_OR(config->model_config.zipformer_ctc.model, "");

  recognizer_config.model_config.canary.encoder =
      SHERPA_ONNX_OR(config->model_config.canary.encoder, "");

  recognizer_config.model_config.canary.decoder =
      SHERPA_ONNX_OR(config->model_config.canary.decoder, "");

  recognizer_config.model_config.canary.src_lang =
      SHERPA_ONNX_OR(config->model_config.canary.src_lang, "");

  recognizer_config.model_config.canary.tgt_lang =
      SHERPA_ONNX_OR(config->model_config.canary.tgt_lang, "");

  recognizer_config.model_config.canary.use_pnc =
      config->model_config.canary.use_pnc;

  recognizer_config.model_config.wenet_ctc.model =
      SHERPA_ONNX_OR(config->model_config.wenet_ctc.model, "");

  recognizer_config.model_config.omnilingual.model =
      SHERPA_ONNX_OR(config->model_config.omnilingual.model, "");

  recognizer_config.model_config.medasr.model =
      SHERPA_ONNX_OR(config->model_config.medasr.model, "");

  recognizer_config.model_config.funasr_nano.encoder_adaptor =
      SHERPA_ONNX_OR(config->model_config.funasr_nano.encoder_adaptor, "");

  recognizer_config.model_config.funasr_nano.llm =
      SHERPA_ONNX_OR(config->model_config.funasr_nano.llm, "");

  recognizer_config.model_config.funasr_nano.embedding =
      SHERPA_ONNX_OR(config->model_config.funasr_nano.embedding, "");

  recognizer_config.model_config.funasr_nano.tokenizer =
      SHERPA_ONNX_OR(config->model_config.funasr_nano.tokenizer, "");

  recognizer_config.model_config.funasr_nano.system_prompt =
      SHERPA_ONNX_OR(config->model_config.funasr_nano.system_prompt,
                     "You are a helpful assistant.");

  recognizer_config.model_config.funasr_nano.user_prompt = SHERPA_ONNX_OR(
      config->model_config.funasr_nano.user_prompt, "语音转写：");

  recognizer_config.model_config.funasr_nano.max_new_tokens =
      SHERPA_ONNX_OR(config->model_config.funasr_nano.max_new_tokens, 512);

  recognizer_config.model_config.funasr_nano.temperature =
      SHERPA_ONNX_OR(config->model_config.funasr_nano.temperature, 1e-6f);

  recognizer_config.model_config.funasr_nano.top_p =
      SHERPA_ONNX_OR(config->model_config.funasr_nano.top_p, 0.8f);

  recognizer_config.model_config.funasr_nano.seed =
      SHERPA_ONNX_OR(config->model_config.funasr_nano.seed, 42);

  recognizer_config.model_config.funasr_nano.language =
      SHERPA_ONNX_OR(config->model_config.funasr_nano.language, "");

  recognizer_config.model_config.funasr_nano.itn =
      config->model_config.funasr_nano.itn;

  recognizer_config.model_config.funasr_nano.hotwords =
      SHERPA_ONNX_OR(config->model_config.funasr_nano.hotwords, "");

  recognizer_config.model_config.fire_red_asr_ctc.model =
      SHERPA_ONNX_OR(config->model_config.fire_red_asr_ctc.model, "");

  recognizer_config.model_config.qwen3_asr.conv_frontend =
      SHERPA_ONNX_OR(config->model_config.qwen3_asr.conv_frontend, "");

  recognizer_config.model_config.qwen3_asr.encoder =
      SHERPA_ONNX_OR(config->model_config.qwen3_asr.encoder, "");

  recognizer_config.model_config.qwen3_asr.decoder =
      SHERPA_ONNX_OR(config->model_config.qwen3_asr.decoder, "");

  recognizer_config.model_config.qwen3_asr.tokenizer =
      SHERPA_ONNX_OR(config->model_config.qwen3_asr.tokenizer, "");

  recognizer_config.model_config.qwen3_asr.max_total_len =
      SHERPA_ONNX_OR(config->model_config.qwen3_asr.max_total_len, 512);

  recognizer_config.model_config.qwen3_asr.max_new_tokens =
      SHERPA_ONNX_OR(config->model_config.qwen3_asr.max_new_tokens, 128);

  recognizer_config.model_config.qwen3_asr.temperature =
      SHERPA_ONNX_OR(config->model_config.qwen3_asr.temperature, 1e-6f);

  recognizer_config.model_config.qwen3_asr.top_p =
      SHERPA_ONNX_OR(config->model_config.qwen3_asr.top_p, 0.8f);

  recognizer_config.model_config.qwen3_asr.seed =
      SHERPA_ONNX_OR(config->model_config.qwen3_asr.seed, 42);

  recognizer_config.model_config.qwen3_asr.hotwords =
      SHERPA_ONNX_OR(config->model_config.qwen3_asr.hotwords, "");

  recognizer_config.model_config.cohere_transcribe.encoder =
      SHERPA_ONNX_OR(config->model_config.cohere_transcribe.encoder, "");

  recognizer_config.model_config.cohere_transcribe.decoder =
      SHERPA_ONNX_OR(config->model_config.cohere_transcribe.decoder, "");

  recognizer_config.model_config.cohere_transcribe.language =
      SHERPA_ONNX_OR(config->model_config.cohere_transcribe.language, "");

  recognizer_config.model_config.cohere_transcribe.use_punct =
      config->model_config.cohere_transcribe.use_punct;

  recognizer_config.model_config.cohere_transcribe.use_itn =
      config->model_config.cohere_transcribe.use_itn;

  recognizer_config.model_config.w2v_bert_ctc.model =
      SHERPA_ONNX_OR(config->model_config.w2v_bert_ctc.model, "");

  recognizer_config.model_config.kaldi.model_dir =
      SHERPA_ONNX_OR(config->model_config.kaldi.model_dir, "");

  recognizer_config.lm_config.model =
      SHERPA_ONNX_OR(config->lm_config.model, "");
  recognizer_config.lm_config.scale =
      SHERPA_ONNX_OR(config->lm_config.scale, 1.0);

  recognizer_config.decoding_method =
      SHERPA_ONNX_OR(config->decoding_method, "greedy_search");

  if (recognizer_config.decoding_method.empty()) {
    recognizer_config.decoding_method = "greedy_search";
  }

  recognizer_config.max_active_paths =
      SHERPA_ONNX_OR(config->max_active_paths, 4);

  recognizer_config.hotwords_file = SHERPA_ONNX_OR(config->hotwords_file, "");
  recognizer_config.hotwords_score =
      SHERPA_ONNX_OR(config->hotwords_score, 1.5);

  recognizer_config.blank_penalty = config->blank_penalty;

  recognizer_config.rule_fsts = SHERPA_ONNX_OR(config->rule_fsts, "");
  recognizer_config.rule_fars = SHERPA_ONNX_OR(config->rule_fars, "");

  recognizer_config.hr.lexicon = SHERPA_ONNX_OR(config->hr.lexicon, "");
  recognizer_config.hr.rule_fsts = SHERPA_ONNX_OR(config->hr.rule_fsts, "");

  recognizer_config.ctc_fst_decoder_config.graph =
      SHERPA_ONNX_OR(config->ctc_fst_decoder_config.graph, "");
  recognizer_config.ctc_fst_decoder_config.max_active =
      SHERPA_ONNX_OR(config->ctc_fst_decoder_config.max_active, 3000);

  if (config->model_config.debug) {
#if __OHOS__
    auto str_vec = sherpa_onnx::SplitString(recognizer_config.ToString(), 128);
    for (const auto &s : str_vec) {
      SHERPA_ONNX_LOGE("%{public}s\n", s.c_str());
      SHERPA_ONNX_LOGE("%s\n", s.c_str());
    }
#else
    SHERPA_ONNX_LOGE("%s", recognizer_config.ToString().c_str());
#endif
  }

  return recognizer_config;
}

const SherpaOnnxOfflineRecognizer *SherpaOnnxCreateOfflineRecognizer(
    const SherpaOnnxOfflineRecognizerConfig *config) {
  sherpa_onnx::OfflineRecognizerConfig recognizer_config =
      GetOfflineRecognizerConfig(config);

  if (!recognizer_config.Validate()) {
    SHERPA_ONNX_LOGE("Errors in config");
    return nullptr;
  }

  SherpaOnnxOfflineRecognizer *recognizer = new SherpaOnnxOfflineRecognizer;

  try {
    recognizer->impl =
        std::make_unique<sherpa_onnx::OfflineRecognizer>(recognizer_config);
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to create OfflineRecognizer: %s", e.what());
    delete recognizer;
    return nullptr;
  }

  return recognizer;
}

void SherpaOnnxOfflineRecognizerSetConfig(
    const SherpaOnnxOfflineRecognizer *recognizer,
    const SherpaOnnxOfflineRecognizerConfig *config) {
  if (!recognizer || !config) return;
  sherpa_onnx::OfflineRecognizerConfig recognizer_config =
      GetOfflineRecognizerConfig(config);
  recognizer->impl->SetConfig(recognizer_config);
}

void SherpaOnnxDestroyOfflineRecognizer(
    const SherpaOnnxOfflineRecognizer *recognizer) {
  if (!recognizer) return;
  delete recognizer;
}

const SherpaOnnxOfflineStream *SherpaOnnxCreateOfflineStream(
    const SherpaOnnxOfflineRecognizer *recognizer) {
  if (!recognizer) return nullptr;
  SherpaOnnxOfflineStream *stream =
      new SherpaOnnxOfflineStream(recognizer->impl->CreateStream());
  return stream;
}

const SherpaOnnxOfflineStream *SherpaOnnxCreateOfflineStreamWithHotwords(
    const SherpaOnnxOfflineRecognizer *recognizer, const char *hotwords) {
  if (!recognizer) return nullptr;
  try {
    SherpaOnnxOfflineStream *stream =
        new SherpaOnnxOfflineStream(recognizer->impl->CreateStream(hotwords));
    return stream;
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to create an offline stream with hotwords: %s",
                     e.what());
    return nullptr;
  }
}

void SherpaOnnxDestroyOfflineStream(const SherpaOnnxOfflineStream *stream) {
  if (!stream) return;
  delete stream;
}

void SherpaOnnxAcceptWaveformOffline(const SherpaOnnxOfflineStream *stream,
                                     int32_t sample_rate, const float *samples,
                                     int32_t n) {
  if (!stream) return;
  stream->impl->AcceptWaveform(sample_rate, samples, n);
}

void SherpaOnnxOfflineStreamSetOption(const SherpaOnnxOfflineStream *stream,
                                      const char *key, const char *value) {
  if (!stream || !key || !value) return;
  stream->impl->SetOption(key, value);
}

const char *SherpaOnnxOfflineStreamGetOption(
    const SherpaOnnxOfflineStream *stream, const char *key) {
  if (!stream || !key) return nullptr;
  return stream->impl->GetOption(key).c_str();
}

int32_t SherpaOnnxOfflineStreamHasOption(const SherpaOnnxOfflineStream *stream,
                                         const char *key) {
  if (!stream || !key) return 0;
  return stream->impl->HasOption(key);
}

void SherpaOnnxDecodeOfflineStream(
    const SherpaOnnxOfflineRecognizer *recognizer,
    const SherpaOnnxOfflineStream *stream) {
  if (!recognizer || !stream) return;
  recognizer->impl->DecodeStream(stream->impl.get());
}

void SherpaOnnxDecodeMultipleOfflineStreams(
    const SherpaOnnxOfflineRecognizer *recognizer,
    const SherpaOnnxOfflineStream **streams, int32_t n) {
  if (!recognizer || !streams) return;
  std::vector<sherpa_onnx::OfflineStream *> ss(n);
  for (int32_t i = 0; i != n; ++i) {
    ss[i] = streams[i]->impl.get();
  }
  recognizer->impl->DecodeStreams(ss.data(), n);
}

const SherpaOnnxOfflineRecognizerResult *SherpaOnnxGetOfflineStreamResult(
    const SherpaOnnxOfflineStream *stream) {
  if (!stream) return nullptr;
  const sherpa_onnx::OfflineRecognitionResult &result =
      stream->impl->GetResult();
  const auto &text = result.text;

  auto r = new SherpaOnnxOfflineRecognizerResult;
  memset(r, 0, sizeof(SherpaOnnxOfflineRecognizerResult));

  r->text = CopyString(text);

  // lang
  const auto &lang = result.lang;
  r->lang = CopyString(lang);

  // emotion
  const auto &emotion = result.emotion;
  r->emotion = CopyString(emotion);

  // event
  const auto &event = result.event;
  r->event = CopyString(event);

  // copy json
  std::string json = result.AsJsonString();
  r->json = CopyString(json);

  // copy tokens
  auto count = result.tokens.size();
  if (count > 0) {
    size_t total_length = 0;
    for (const auto &token : result.tokens) {
      // +1 for the null character at the end of each token
      total_length += token.size() + 1;
    }

    r->count = count;
    // Each word ends with nullptr
    char *tokens = new char[total_length]{};
    char **tokens_temp = new char *[r->count];
    int32_t pos = 0;
    for (int32_t i = 0; i < r->count; ++i) {
      tokens_temp[i] = tokens + pos;
      memcpy(tokens + pos, result.tokens[i].c_str(), result.tokens[i].size());
      // +1 to move past the null character
      pos += result.tokens[i].size() + 1;
    }
    r->tokens_arr = tokens_temp;

    if (!result.timestamps.empty() && result.timestamps.size() == r->count) {
      r->timestamps = new float[r->count];
      std::copy(result.timestamps.begin(), result.timestamps.end(),
                r->timestamps);
    } else {
      r->timestamps = nullptr;
    }

    if (!result.durations.empty() && result.durations.size() == r->count) {
      r->durations = new float[r->count];
      std::copy(result.durations.begin(), result.durations.end(), r->durations);
    } else {
      r->durations = nullptr;
    }

    if (!result.ys_log_probs.empty() &&
        result.ys_log_probs.size() == r->count) {
      r->ys_log_probs = new float[r->count];
      std::copy(result.ys_log_probs.begin(), result.ys_log_probs.end(),
                r->ys_log_probs);
    } else {
      r->ys_log_probs = nullptr;
    }

    r->tokens = tokens;
  } else {
    r->count = 0;
    r->timestamps = nullptr;
    r->tokens = nullptr;
    r->tokens_arr = nullptr;
    r->ys_log_probs = nullptr;
  }

  // Copy vocab_log_probs (flattened row-major: count * vocab_size)
  if (!result.vocab_log_probs.empty() &&
      static_cast<int32_t>(result.vocab_log_probs.size()) == r->count &&
      !result.vocab_log_probs[0].empty()) {
    int32_t vocab_size =
        static_cast<int32_t>(result.vocab_log_probs[0].size());
    r->vocab_size = vocab_size;
    float *flat = new float[r->count * vocab_size];
    for (int32_t i = 0; i < r->count; ++i) {
      std::copy(result.vocab_log_probs[i].begin(),
                result.vocab_log_probs[i].end(), flat + i * vocab_size);
    }
    r->vocab_log_probs = flat;
  } else {
    r->vocab_log_probs = nullptr;
    r->vocab_size = 0;
  }

  // Copy segment-level timestamps (from Whisper with segment timestamps)
  auto segment_count = result.segment_texts.size();
  if (segment_count > 0 && result.segment_timestamps.size() == segment_count &&
      result.segment_durations.size() == segment_count) {
    r->segment_count = segment_count;

    // Copy segment timestamps
    float *timestamps = new float[segment_count];
    std::copy(result.segment_timestamps.begin(),
              result.segment_timestamps.end(), timestamps);
    r->segment_timestamps = timestamps;

    // Copy segment durations
    float *durations = new float[segment_count];
    std::copy(result.segment_durations.begin(), result.segment_durations.end(),
              durations);
    r->segment_durations = durations;

    // Copy segment texts (similar to tokens)
    size_t total_length = 0;
    for (const auto &seg_text : result.segment_texts) {
      total_length += seg_text.size() + 1;  // +1 for null terminator
    }

    char *segment_texts = new char[total_length]{};
    char **segment_texts_temp = new char *[segment_count];
    int32_t pos = 0;
    for (int32_t i = 0; i < static_cast<int32_t>(segment_count); ++i) {
      segment_texts_temp[i] = segment_texts + pos;
      memcpy(segment_texts + pos, result.segment_texts[i].c_str(),
             result.segment_texts[i].size());
      pos += result.segment_texts[i].size() + 1;
    }
    r->segment_texts = segment_texts;
    r->segment_texts_arr = segment_texts_temp;
  } else {
    r->segment_count = 0;
    r->segment_timestamps = nullptr;
    r->segment_durations = nullptr;
    r->segment_texts = nullptr;
    r->segment_texts_arr = nullptr;
  }

  // NB: vocab_log_probs / vocab_size are set above (before the segment block).

  return r;
}

void SherpaOnnxDestroyOfflineRecognizerResult(
    const SherpaOnnxOfflineRecognizerResult *r) {
  if (r) {
    delete[] r->text;
    delete[] r->timestamps;
    delete[] r->durations;
    delete[] r->ys_log_probs;
    delete[] r->tokens;
    delete[] r->tokens_arr;
    delete[] r->json;
    delete[] r->lang;
    delete[] r->emotion;
    delete[] r->event;
    delete[] r->segment_timestamps;
    delete[] r->segment_durations;
    delete[] r->segment_texts;
    delete[] r->segment_texts_arr;
    delete[] r->vocab_log_probs;
    delete r;
  }
}

const char *SherpaOnnxGetOfflineStreamResultAsJson(
    const SherpaOnnxOfflineStream *stream) {
  const sherpa_onnx::OfflineRecognitionResult &result =
      stream->impl->GetResult();
  std::string json = result.AsJsonString();
  return CopyString(json);
}

void SherpaOnnxDestroyOfflineStreamResultJson(const char *s) {
  if (!s) return;
  delete[] s;
}

// ============================================================
// For Keyword Spot
// ============================================================

struct SherpaOnnxKeywordSpotter {
  std::unique_ptr<sherpa_onnx::KeywordSpotter> impl;
};

static sherpa_onnx::KeywordSpotterConfig GetKeywordSpotterConfig(
    const SherpaOnnxKeywordSpotterConfig *config) {
  sherpa_onnx::KeywordSpotterConfig spotter_config;

  spotter_config.feat_config.sampling_rate =
      SHERPA_ONNX_OR(config->feat_config.sample_rate, 16000);
  spotter_config.feat_config.feature_dim =
      SHERPA_ONNX_OR(config->feat_config.feature_dim, 80);

  spotter_config.model_config.transducer.encoder =
      SHERPA_ONNX_OR(config->model_config.transducer.encoder, "");
  spotter_config.model_config.transducer.decoder =
      SHERPA_ONNX_OR(config->model_config.transducer.decoder, "");
  spotter_config.model_config.transducer.joiner =
      SHERPA_ONNX_OR(config->model_config.transducer.joiner, "");

  spotter_config.model_config.paraformer.encoder =
      SHERPA_ONNX_OR(config->model_config.paraformer.encoder, "");
  spotter_config.model_config.paraformer.decoder =
      SHERPA_ONNX_OR(config->model_config.paraformer.decoder, "");

  spotter_config.model_config.zipformer2_ctc.model =
      SHERPA_ONNX_OR(config->model_config.zipformer2_ctc.model, "");

  spotter_config.model_config.nemo_ctc.model =
      SHERPA_ONNX_OR(config->model_config.nemo_ctc.model, "");

  spotter_config.model_config.tokens =
      SHERPA_ONNX_OR(config->model_config.tokens, "");
  if (config->model_config.tokens_buf &&
      config->model_config.tokens_buf_size > 0) {
    spotter_config.model_config.tokens_buf = std::string(
        config->model_config.tokens_buf, config->model_config.tokens_buf_size);
  }

  spotter_config.model_config.num_threads =
      GetNumThreads(config->model_config.num_threads);
  spotter_config.model_config.provider_config.provider =
      SHERPA_ONNX_OR(config->model_config.provider, "cpu");
  if (spotter_config.model_config.provider_config.provider.empty()) {
    spotter_config.model_config.provider_config.provider = "cpu";
  }

  spotter_config.model_config.model_type =
      SHERPA_ONNX_OR(config->model_config.model_type, "");
  spotter_config.model_config.debug = config->model_config.debug;

  spotter_config.max_active_paths = SHERPA_ONNX_OR(config->max_active_paths, 4);

  spotter_config.num_trailing_blanks =
      SHERPA_ONNX_OR(config->num_trailing_blanks, 1);

  spotter_config.keywords_score = SHERPA_ONNX_OR(config->keywords_score, 1.0);

  spotter_config.keywords_threshold =
      SHERPA_ONNX_OR(config->keywords_threshold, 0.25);

  spotter_config.keywords_file = SHERPA_ONNX_OR(config->keywords_file, "");
  if (config->keywords_buf && config->keywords_buf_size > 0) {
    spotter_config.keywords_buf =
        std::string(config->keywords_buf, config->keywords_buf_size);
  }

  if (spotter_config.model_config.debug) {
#if __OHOS__
    SHERPA_ONNX_LOGE("%{public}s\n", spotter_config.ToString().c_str());
#else
    SHERPA_ONNX_LOGE("%s\n", spotter_config.ToString().c_str());
#endif
  }

  return spotter_config;
}

const SherpaOnnxKeywordSpotter *SherpaOnnxCreateKeywordSpotter(
    const SherpaOnnxKeywordSpotterConfig *config) {
  auto spotter_config = GetKeywordSpotterConfig(config);
  if (!spotter_config.Validate()) {
    SHERPA_ONNX_LOGE("Errors in config!");
    return nullptr;
  }

  SherpaOnnxKeywordSpotter *spotter = new SherpaOnnxKeywordSpotter;

  try {
    spotter->impl =
        std::make_unique<sherpa_onnx::KeywordSpotter>(spotter_config);
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to create KeywordSpotter: %s", e.what());
    delete spotter;
    return nullptr;
  }

  return spotter;
}

void SherpaOnnxDestroyKeywordSpotter(const SherpaOnnxKeywordSpotter *spotter) {
  if (!spotter) return;
  delete spotter;
}

const SherpaOnnxOnlineStream *SherpaOnnxCreateKeywordStream(
    const SherpaOnnxKeywordSpotter *spotter) {
  if (!spotter) return nullptr;
  SherpaOnnxOnlineStream *stream =
      new SherpaOnnxOnlineStream(spotter->impl->CreateStream());
  return stream;
}

const SherpaOnnxOnlineStream *SherpaOnnxCreateKeywordStreamWithKeywords(
    const SherpaOnnxKeywordSpotter *spotter, const char *keywords) {
  if (!spotter) return nullptr;
  if (!keywords) return nullptr;
  auto stream = spotter->impl->CreateStream(keywords);
  if (!stream) return nullptr;
  return new SherpaOnnxOnlineStream(std::move(stream));
}

int32_t SherpaOnnxIsKeywordStreamReady(const SherpaOnnxKeywordSpotter *spotter,
                                       const SherpaOnnxOnlineStream *stream) {
  if (!spotter || !stream) return 0;
  return spotter->impl->IsReady(stream->impl.get());
}

void SherpaOnnxDecodeKeywordStream(const SherpaOnnxKeywordSpotter *spotter,
                                   const SherpaOnnxOnlineStream *stream) {
  if (!spotter || !stream) return;
  spotter->impl->DecodeStream(stream->impl.get());
}

void SherpaOnnxResetKeywordStream(const SherpaOnnxKeywordSpotter *spotter,
                                  const SherpaOnnxOnlineStream *stream) {
  if (!spotter || !stream) return;
  spotter->impl->Reset(stream->impl.get());
}

void SherpaOnnxDecodeMultipleKeywordStreams(
    const SherpaOnnxKeywordSpotter *spotter,
    const SherpaOnnxOnlineStream **streams, int32_t n) {
  if (!spotter || !streams || n <= 0) return;
  std::vector<sherpa_onnx::OnlineStream *> ss(n);
  for (int32_t i = 0; i != n; ++i) {
    ss[i] = streams[i]->impl.get();
  }
  spotter->impl->DecodeStreams(ss.data(), n);
}

const SherpaOnnxKeywordResult *SherpaOnnxGetKeywordResult(
    const SherpaOnnxKeywordSpotter *spotter,
    const SherpaOnnxOnlineStream *stream) {
  if (!spotter || !stream) return nullptr;
  const sherpa_onnx::KeywordResult &result =
      spotter->impl->GetResult(stream->impl.get());
  const auto &keyword = result.keyword;

  auto r = new SherpaOnnxKeywordResult;
  memset(r, 0, sizeof(SherpaOnnxKeywordResult));

  r->start_time = result.start_time;

  // copy keyword
  r->keyword = CopyString(keyword);

  // copy json
  std::string json = result.AsJsonString();
  r->json = CopyString(json);

  // copy tokens
  auto count = result.tokens.size();
  if (count > 0) {
    size_t total_length = 0;
    for (const auto &token : result.tokens) {
      // +1 for the null character at the end of each token
      total_length += token.size() + 1;
    }

    r->count = count;
    // Each word ends with nullptr
    char *pTokens = new char[total_length]{};
    char **tokens_temp = new char *[r->count];
    int32_t pos = 0;
    for (int32_t i = 0; i < r->count; ++i) {
      tokens_temp[i] = pTokens + pos;
      memcpy(pTokens + pos, result.tokens[i].c_str(), result.tokens[i].size());
      // +1 to move past the null character
      pos += result.tokens[i].size() + 1;
    }
    r->tokens = pTokens;
    r->tokens_arr = tokens_temp;

    if (!result.timestamps.empty()) {
      r->timestamps = new float[result.timestamps.size()];
      std::copy(result.timestamps.begin(), result.timestamps.end(),
                r->timestamps);
    } else {
      r->timestamps = nullptr;
    }

  } else {
    r->count = 0;
    r->timestamps = nullptr;
    r->tokens = nullptr;
    r->tokens_arr = nullptr;
  }

  return r;
}

void SherpaOnnxDestroyKeywordResult(const SherpaOnnxKeywordResult *r) {
  if (r) {
    delete[] r->keyword;
    delete[] r->json;
    delete[] r->tokens;
    delete[] r->tokens_arr;
    delete[] r->timestamps;
    delete r;
  }
}

const char *SherpaOnnxGetKeywordResultAsJson(
    const SherpaOnnxKeywordSpotter *spotter,
    const SherpaOnnxOnlineStream *stream) {
  if (!spotter || !stream) return nullptr;
  const sherpa_onnx::KeywordResult &result =
      spotter->impl->GetResult(stream->impl.get());

  std::string json = result.AsJsonString();
  return CopyString(json);
}

void SherpaOnnxFreeKeywordResultJson(const char *s) {
  if (!s) return;
  delete[] s;
}

// ============================================================
// For VAD
// ============================================================
//
struct SherpaOnnxCircularBuffer {
  std::unique_ptr<sherpa_onnx::CircularBuffer> impl;
};

const SherpaOnnxCircularBuffer *SherpaOnnxCreateCircularBuffer(
    int32_t capacity) {
  SherpaOnnxCircularBuffer *buffer = new SherpaOnnxCircularBuffer;
  buffer->impl = std::make_unique<sherpa_onnx::CircularBuffer>(capacity);
  return buffer;
}

void SherpaOnnxDestroyCircularBuffer(const SherpaOnnxCircularBuffer *buffer) {
  if (!buffer) return;
  delete buffer;
}

void SherpaOnnxCircularBufferPush(const SherpaOnnxCircularBuffer *buffer,
                                  const float *p, int32_t n) {
  if (!buffer) return;
  buffer->impl->Push(p, n);
}

const float *SherpaOnnxCircularBufferGet(const SherpaOnnxCircularBuffer *buffer,
                                         int64_t start_index, int32_t n) {
  if (!buffer) return nullptr;
  std::vector<float> v = buffer->impl->Get(start_index, n);

  float *p = nullptr;
  if (!v.empty()) {
    p = new float[v.size()]();
    std::copy(v.begin(), v.end(), p);
  }

  return p;
}

void SherpaOnnxCircularBufferFree(const float *p) {
  if (!p) return;
  delete[] p;
}

void SherpaOnnxCircularBufferPop(const SherpaOnnxCircularBuffer *buffer,
                                 int32_t n) {
  if (!buffer) return;
  buffer->impl->Pop(n);
}

int32_t SherpaOnnxCircularBufferSize(const SherpaOnnxCircularBuffer *buffer) {
  if (!buffer) return 0;
  return buffer->impl->Size();
}

int64_t SherpaOnnxCircularBufferHead(const SherpaOnnxCircularBuffer *buffer) {
  if (!buffer) return 0;
  return buffer->impl->Head();
}

void SherpaOnnxCircularBufferReset(const SherpaOnnxCircularBuffer *buffer) {
  if (!buffer) return;
  buffer->impl->Reset();
}

struct SherpaOnnxVoiceActivityDetector {
  std::unique_ptr<sherpa_onnx::VoiceActivityDetector> impl;
};

static sherpa_onnx::VadModelConfig GetVadModelConfig(
    const SherpaOnnxVadModelConfig *config) {
  sherpa_onnx::VadModelConfig vad_config;

  vad_config.silero_vad.model = SHERPA_ONNX_OR(config->silero_vad.model, "");
  vad_config.silero_vad.threshold =
      SHERPA_ONNX_OR(config->silero_vad.threshold, 0.5);

  vad_config.silero_vad.min_silence_duration =
      SHERPA_ONNX_OR(config->silero_vad.min_silence_duration, 0.5);

  vad_config.silero_vad.min_speech_duration =
      SHERPA_ONNX_OR(config->silero_vad.min_speech_duration, 0.25);

  vad_config.silero_vad.window_size =
      SHERPA_ONNX_OR(config->silero_vad.window_size, 512);

  vad_config.silero_vad.max_speech_duration =
      SHERPA_ONNX_OR(config->silero_vad.max_speech_duration, 20);

  vad_config.ten_vad.model = SHERPA_ONNX_OR(config->ten_vad.model, "");
  vad_config.ten_vad.threshold = SHERPA_ONNX_OR(config->ten_vad.threshold, 0.5);

  vad_config.ten_vad.min_silence_duration =
      SHERPA_ONNX_OR(config->ten_vad.min_silence_duration, 0.5);

  vad_config.ten_vad.min_speech_duration =
      SHERPA_ONNX_OR(config->ten_vad.min_speech_duration, 0.25);

  vad_config.ten_vad.window_size =
      SHERPA_ONNX_OR(config->ten_vad.window_size, 256);

  vad_config.ten_vad.max_speech_duration =
      SHERPA_ONNX_OR(config->ten_vad.max_speech_duration, 20);

  vad_config.fire_red_vad.model =
      SHERPA_ONNX_OR(config->fire_red_vad.model, "");
  vad_config.fire_red_vad.threshold =
      SHERPA_ONNX_OR(config->fire_red_vad.threshold, 0.5);
  vad_config.fire_red_vad.min_silence_duration =
      SHERPA_ONNX_OR(config->fire_red_vad.min_silence_duration, 0.25);
  vad_config.fire_red_vad.min_speech_duration =
      SHERPA_ONNX_OR(config->fire_red_vad.min_speech_duration, 0.25);
  vad_config.fire_red_vad.max_speech_duration =
      SHERPA_ONNX_OR(config->fire_red_vad.max_speech_duration, 20);

  vad_config.num_threads = GetNumThreads(config->num_threads);
  vad_config.provider = SHERPA_ONNX_OR(config->provider, "cpu");
  if (vad_config.provider.empty()) {
    vad_config.provider = "cpu";
  }

  vad_config.debug = config->debug;

  if (vad_config.debug) {
#if __OHOS__
    SHERPA_ONNX_LOGE("%{public}s\n", vad_config.ToString().c_str());
#else
    SHERPA_ONNX_LOGE("%s\n", vad_config.ToString().c_str());
#endif
  }

  return vad_config;
}

const SherpaOnnxVoiceActivityDetector *SherpaOnnxCreateVoiceActivityDetector(
    const SherpaOnnxVadModelConfig *config, float buffer_size_in_seconds) {
  if (!config) {
    SHERPA_ONNX_LOGE("vad config is nullptr");
    return nullptr;
  }

  auto vad_config = GetVadModelConfig(config);

  if (!vad_config.Validate()) {
    SHERPA_ONNX_LOGE("Errors in config");
    return nullptr;
  }

  SherpaOnnxVoiceActivityDetector *p = new SherpaOnnxVoiceActivityDetector;
  try {
    p->impl = std::make_unique<sherpa_onnx::VoiceActivityDetector>(
        vad_config, buffer_size_in_seconds);
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to create VoiceActivityDetector: %s", e.what());
    delete p;
    return nullptr;
  }

  return p;
}

void SherpaOnnxDestroyVoiceActivityDetector(
    const SherpaOnnxVoiceActivityDetector *p) {
  if (!p) return;
  delete p;
}

int32_t SherpaOnnxVoiceActivityDetectorSampleRate(
    const SherpaOnnxVoiceActivityDetector *p) {
  if (!p) {
    SHERPA_ONNX_LOGE("vad is nullptr");
    return 0;
  }
  return p->impl->SampleRate();
}

static const SherpaOnnxSpeechSegment *CopyVadSpeechSegment(
    const sherpa_onnx::SpeechSegment &segment, bool warn_if_empty) {
  if (segment.samples.empty()) {
    if (warn_if_empty) {
      SHERPA_ONNX_LOGE("VAD segment queue is empty");
    }
    return nullptr;
  }

  auto samples = std::make_unique<float[]>(segment.samples.size());
  std::copy(segment.samples.begin(), segment.samples.end(), samples.get());
  auto ans = std::make_unique<SherpaOnnxSpeechSegment>();
  ans->start = segment.start;
  ans->n = segment.samples.size();
  ans->samples = samples.release();
  return ans.release();
}

const SherpaOnnxOnlineStream *SherpaOnnxVoiceActivityDetectorCreateStream(
    const SherpaOnnxVoiceActivityDetector *p) {
  if (!p) {
    SHERPA_ONNX_LOGE("vad is nullptr");
    return nullptr;
  }
  try {
    return new SherpaOnnxOnlineStream(p->impl->CreateStream());
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to create VAD stream: %s", e.what());
    return nullptr;
  }
}

int32_t SherpaOnnxVoiceActivityDetectorIsReady(
    const SherpaOnnxVoiceActivityDetector *p,
    const SherpaOnnxOnlineStream *stream) {
  if (!p || !stream) {
    SHERPA_ONNX_LOGE("vad or stream is nullptr");
    return 0;
  }
  try {
    return p->impl->IsReady(stream->impl.get());
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("VAD IsReady failed: %s", e.what());
    return 0;
  }
}

void SherpaOnnxVoiceActivityDetectorProcess(
    const SherpaOnnxVoiceActivityDetector *p,
    const SherpaOnnxOnlineStream *stream) {
  if (!p || !stream) {
    SHERPA_ONNX_LOGE("vad or stream is nullptr");
    return;
  }
  try {
    p->impl->Process(stream->impl.get());
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("VAD Process failed: %s", e.what());
  }
}

int32_t SherpaOnnxVoiceActivityDetectorEmptyWithStream(
    const SherpaOnnxVoiceActivityDetector *p,
    const SherpaOnnxOnlineStream *stream) {
  if (!p || !stream) {
    SHERPA_ONNX_LOGE("vad or stream is nullptr");
    return 1;
  }
  try {
    return p->impl->Empty(stream->impl.get());
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("VAD EmptyWithStream failed: %s", e.what());
    return 1;
  }
}

int32_t SherpaOnnxVoiceActivityDetectorDetectedWithStream(
    const SherpaOnnxVoiceActivityDetector *p,
    const SherpaOnnxOnlineStream *stream) {
  if (!p || !stream) {
    SHERPA_ONNX_LOGE("vad or stream is nullptr");
    return 0;
  }
  try {
    return p->impl->IsSpeechDetected(stream->impl.get());
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("VAD DetectedWithStream failed: %s", e.what());
    return 0;
  }
}

void SherpaOnnxVoiceActivityDetectorPopWithStream(
    const SherpaOnnxVoiceActivityDetector *p,
    const SherpaOnnxOnlineStream *stream) {
  if (!p || !stream) {
    SHERPA_ONNX_LOGE("vad or stream is nullptr");
    return;
  }
  try {
    p->impl->Pop(stream->impl.get());
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("VAD PopWithStream failed: %s", e.what());
  }
}

void SherpaOnnxVoiceActivityDetectorClearWithStream(
    const SherpaOnnxVoiceActivityDetector *p,
    const SherpaOnnxOnlineStream *stream) {
  if (!p || !stream) {
    SHERPA_ONNX_LOGE("vad or stream is nullptr");
    return;
  }
  try {
    p->impl->Clear(stream->impl.get());
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("VAD ClearWithStream failed: %s", e.what());
  }
}

const SherpaOnnxSpeechSegment *SherpaOnnxVoiceActivityDetectorFrontWithStream(
    const SherpaOnnxVoiceActivityDetector *p,
    const SherpaOnnxOnlineStream *stream) {
  if (!p || !stream) {
    SHERPA_ONNX_LOGE("vad or stream is nullptr");
    return nullptr;
  }
  try {
    const auto &segment = p->impl->Front(stream->impl.get());
    return CopyVadSpeechSegment(segment, true);
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("VAD FrontWithStream failed: %s", e.what());
    return nullptr;
  }
}

const SherpaOnnxSpeechSegment *
SherpaOnnxVoiceActivityDetectorCurrentSegmentWithStream(
    const SherpaOnnxVoiceActivityDetector *p,
    const SherpaOnnxOnlineStream *stream) {
  if (!p || !stream) {
    SHERPA_ONNX_LOGE("vad or stream is nullptr");
    return nullptr;
  }
  try {
    const auto segment = p->impl->CurrentSpeechSegment(stream->impl.get());
    return CopyVadSpeechSegment(segment, false);
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("VAD CurrentSegmentWithStream failed: %s", e.what());
    return nullptr;
  }
}

void SherpaOnnxVoiceActivityDetectorResetWithStream(
    const SherpaOnnxVoiceActivityDetector *p,
    const SherpaOnnxOnlineStream *stream) {
  if (!p || !stream) {
    SHERPA_ONNX_LOGE("vad or stream is nullptr");
    return;
  }
  try {
    p->impl->Reset(stream->impl.get());
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("VAD ResetWithStream failed: %s", e.what());
  }
}

void SherpaOnnxVoiceActivityDetectorFlushWithStream(
    const SherpaOnnxVoiceActivityDetector *p,
    const SherpaOnnxOnlineStream *stream) {
  if (!p || !stream) {
    SHERPA_ONNX_LOGE("vad or stream is nullptr");
    return;
  }
  try {
    p->impl->Flush(stream->impl.get());
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("VAD FlushWithStream failed: %s", e.what());
  }
}

void SherpaOnnxVoiceActivityDetectorAcceptWaveform(
    const SherpaOnnxVoiceActivityDetector *p, const float *samples, int32_t n) {
  if (!p) {
    SHERPA_ONNX_LOGE("vad is nullptr");
    return;
  }

  if (!samples) {
    SHERPA_ONNX_LOGE("samples is nullptr");
    return;
  }

  p->impl->AcceptWaveform(samples, n);
}

int32_t SherpaOnnxVoiceActivityDetectorEmpty(
    const SherpaOnnxVoiceActivityDetector *p) {
  if (!p) {
    SHERPA_ONNX_LOGE("vad is nullptr");
    return 1;  // 1 means it is empty
  }

  return p->impl->Empty();
}

int32_t SherpaOnnxVoiceActivityDetectorDetected(
    const SherpaOnnxVoiceActivityDetector *p) {
  if (!p) {
    SHERPA_ONNX_LOGE("vad is nullptr");
    return 0;
  }

  return p->impl->IsSpeechDetected();
}

void SherpaOnnxVoiceActivityDetectorPop(
    const SherpaOnnxVoiceActivityDetector *p) {
  if (!p) {
    SHERPA_ONNX_LOGE("vad is nullptr");
    return;
  }

  p->impl->Pop();
}

void SherpaOnnxVoiceActivityDetectorClear(
    const SherpaOnnxVoiceActivityDetector *p) {
  if (!p) {
    SHERPA_ONNX_LOGE("vad is nullptr");
    return;
  }

  p->impl->Clear();
}

const SherpaOnnxSpeechSegment *SherpaOnnxVoiceActivityDetectorFront(
    const SherpaOnnxVoiceActivityDetector *p) {
  if (!p) {
    SHERPA_ONNX_LOGE("vad is nullptr");
    return nullptr;
  }

  const auto &segment = p->impl->Front();
  return CopyVadSpeechSegment(segment, true);
}

void SherpaOnnxDestroySpeechSegment(const SherpaOnnxSpeechSegment *p) {
  if (p) {
    delete[] p->samples;
    delete p;
  }
}

void SherpaOnnxVoiceActivityDetectorReset(
    const SherpaOnnxVoiceActivityDetector *p) {
  if (!p) {
    SHERPA_ONNX_LOGE("vad is nullptr");
    return;
  }

  p->impl->Reset();
}

void SherpaOnnxVoiceActivityDetectorFlush(
    const SherpaOnnxVoiceActivityDetector *p) {
  if (!p) {
    SHERPA_ONNX_LOGE("vad is nullptr");
    return;
  }

  p->impl->Flush();
}

#if SHERPA_ONNX_ENABLE_TTS == 1
struct SherpaOnnxOfflineTts {
  std::unique_ptr<sherpa_onnx::OfflineTts> impl;
};

static sherpa_onnx::OfflineTtsConfig GetOfflineTtsConfig(
    const SherpaOnnxOfflineTtsConfig *config) {
  sherpa_onnx::OfflineTtsConfig tts_config;

  // vits
  tts_config.model.vits.model = SHERPA_ONNX_OR(config->model.vits.model, "");
  tts_config.model.vits.lexicon =
      SHERPA_ONNX_OR(config->model.vits.lexicon, "");
  tts_config.model.vits.tokens = SHERPA_ONNX_OR(config->model.vits.tokens, "");
  tts_config.model.vits.data_dir =
      SHERPA_ONNX_OR(config->model.vits.data_dir, "");
  tts_config.model.vits.noise_scale =
      SHERPA_ONNX_OR(config->model.vits.noise_scale, 0.667);
  tts_config.model.vits.noise_scale_w =
      SHERPA_ONNX_OR(config->model.vits.noise_scale_w, 0.8);
  tts_config.model.vits.length_scale =
      SHERPA_ONNX_OR(config->model.vits.length_scale, 1.0);

  // matcha
  tts_config.model.matcha.acoustic_model =
      SHERPA_ONNX_OR(config->model.matcha.acoustic_model, "");
  tts_config.model.matcha.vocoder =
      SHERPA_ONNX_OR(config->model.matcha.vocoder, "");
  tts_config.model.matcha.lexicon =
      SHERPA_ONNX_OR(config->model.matcha.lexicon, "");
  tts_config.model.matcha.tokens =
      SHERPA_ONNX_OR(config->model.matcha.tokens, "");
  tts_config.model.matcha.data_dir =
      SHERPA_ONNX_OR(config->model.matcha.data_dir, "");
  tts_config.model.matcha.noise_scale =
      SHERPA_ONNX_OR(config->model.matcha.noise_scale, 0.667);
  tts_config.model.matcha.length_scale =
      SHERPA_ONNX_OR(config->model.matcha.length_scale, 1.0);

  // kokoro
  tts_config.model.kokoro.model =
      SHERPA_ONNX_OR(config->model.kokoro.model, "");
  tts_config.model.kokoro.voices =
      SHERPA_ONNX_OR(config->model.kokoro.voices, "");
  tts_config.model.kokoro.tokens =
      SHERPA_ONNX_OR(config->model.kokoro.tokens, "");
  tts_config.model.kokoro.data_dir =
      SHERPA_ONNX_OR(config->model.kokoro.data_dir, "");
  tts_config.model.kokoro.length_scale =
      SHERPA_ONNX_OR(config->model.kokoro.length_scale, 1.0);
  tts_config.model.kokoro.lexicon =
      SHERPA_ONNX_OR(config->model.kokoro.lexicon, "");
  tts_config.model.kokoro.lang = SHERPA_ONNX_OR(config->model.kokoro.lang, "");

  // kitten
  tts_config.model.kitten.model =
      SHERPA_ONNX_OR(config->model.kitten.model, "");
  tts_config.model.kitten.voices =
      SHERPA_ONNX_OR(config->model.kitten.voices, "");
  tts_config.model.kitten.tokens =
      SHERPA_ONNX_OR(config->model.kitten.tokens, "");
  tts_config.model.kitten.data_dir =
      SHERPA_ONNX_OR(config->model.kitten.data_dir, "");
  tts_config.model.kitten.length_scale =
      SHERPA_ONNX_OR(config->model.kitten.length_scale, 1.0);
  tts_config.model.kitten.lexicon =
      SHERPA_ONNX_OR(config->model.kitten.lexicon, "");

  // zipvoice
  tts_config.model.zipvoice.tokens =
      SHERPA_ONNX_OR(config->model.zipvoice.tokens, "");
  tts_config.model.zipvoice.encoder =
      SHERPA_ONNX_OR(config->model.zipvoice.encoder, "");
  tts_config.model.zipvoice.decoder =
      SHERPA_ONNX_OR(config->model.zipvoice.decoder, "");
  tts_config.model.zipvoice.vocoder =
      SHERPA_ONNX_OR(config->model.zipvoice.vocoder, "");
  tts_config.model.zipvoice.data_dir =
      SHERPA_ONNX_OR(config->model.zipvoice.data_dir, "");
  tts_config.model.zipvoice.lexicon =
      SHERPA_ONNX_OR(config->model.zipvoice.lexicon, "");
  tts_config.model.zipvoice.feat_scale =
      SHERPA_ONNX_OR(config->model.zipvoice.feat_scale, 0.1f);
  tts_config.model.zipvoice.t_shift =
      SHERPA_ONNX_OR(config->model.zipvoice.t_shift, 0.5f);
  tts_config.model.zipvoice.target_rms =
      SHERPA_ONNX_OR(config->model.zipvoice.target_rms, 0.1f);
  tts_config.model.zipvoice.guidance_scale =
      SHERPA_ONNX_OR(config->model.zipvoice.guidance_scale, 1.0f);

  // pocket
  tts_config.model.pocket.lm_flow =
      SHERPA_ONNX_OR(config->model.pocket.lm_flow, "");
  tts_config.model.pocket.lm_main =
      SHERPA_ONNX_OR(config->model.pocket.lm_main, "");
  tts_config.model.pocket.encoder =
      SHERPA_ONNX_OR(config->model.pocket.encoder, "");
  tts_config.model.pocket.decoder =
      SHERPA_ONNX_OR(config->model.pocket.decoder, "");
  tts_config.model.pocket.text_conditioner =
      SHERPA_ONNX_OR(config->model.pocket.text_conditioner, "");
  tts_config.model.pocket.vocab_json =
      SHERPA_ONNX_OR(config->model.pocket.vocab_json, "");
  tts_config.model.pocket.token_scores_json =
      SHERPA_ONNX_OR(config->model.pocket.token_scores_json, "");
  if (config->model.pocket.voice_embedding_cache_capacity >= 0) {
    tts_config.model.pocket.voice_embedding_cache_capacity =
        config->model.pocket.voice_embedding_cache_capacity;
  } else {
    tts_config.model.pocket.voice_embedding_cache_capacity = 50;
  }

  // supertonic
  tts_config.model.supertonic.duration_predictor =
      SHERPA_ONNX_OR(config->model.supertonic.duration_predictor, "");
  tts_config.model.supertonic.text_encoder =
      SHERPA_ONNX_OR(config->model.supertonic.text_encoder, "");
  tts_config.model.supertonic.vector_estimator =
      SHERPA_ONNX_OR(config->model.supertonic.vector_estimator, "");
  tts_config.model.supertonic.vocoder =
      SHERPA_ONNX_OR(config->model.supertonic.vocoder, "");
  tts_config.model.supertonic.tts_json =
      SHERPA_ONNX_OR(config->model.supertonic.tts_json, "");
  tts_config.model.supertonic.unicode_indexer =
      SHERPA_ONNX_OR(config->model.supertonic.unicode_indexer, "");
  tts_config.model.supertonic.voice_style =
      SHERPA_ONNX_OR(config->model.supertonic.voice_style, "");

  tts_config.model.num_threads = GetNumThreads(config->model.num_threads);
  tts_config.model.debug = config->model.debug;
  tts_config.model.provider = SHERPA_ONNX_OR(config->model.provider, "cpu");
  if (tts_config.model.provider.empty()) {
    tts_config.model.provider = "cpu";
  }

  tts_config.rule_fsts = SHERPA_ONNX_OR(config->rule_fsts, "");
  tts_config.rule_fars = SHERPA_ONNX_OR(config->rule_fars, "");
  tts_config.max_num_sentences = SHERPA_ONNX_OR(config->max_num_sentences, 1);
  tts_config.silence_scale = SHERPA_ONNX_OR(config->silence_scale, 0.2);

  if (tts_config.model.debug) {
#if __OHOS__
    SHERPA_ONNX_LOGE("%{public}s\n", tts_config.ToString().c_str());
#else
    SHERPA_ONNX_LOGE("%s\n", tts_config.ToString().c_str());
#endif
  }

  return tts_config;
}

const SherpaOnnxOfflineTts *SherpaOnnxCreateOfflineTts(
    const SherpaOnnxOfflineTtsConfig *config) {
  auto tts_config = GetOfflineTtsConfig(config);

  if (!tts_config.Validate()) {
    SHERPA_ONNX_LOGE("Errors in config");
    return nullptr;
  }

  SherpaOnnxOfflineTts *tts = new SherpaOnnxOfflineTts;

  try {
    tts->impl = std::make_unique<sherpa_onnx::OfflineTts>(tts_config);
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to create OfflineTts: %s", e.what());
    delete tts;
    return nullptr;
  }

  return tts;
}

void SherpaOnnxDestroyOfflineTts(const SherpaOnnxOfflineTts *tts) {
  if (!tts) return;
  delete tts;
}

int32_t SherpaOnnxOfflineTtsSampleRate(const SherpaOnnxOfflineTts *tts) {
  return tts->impl->SampleRate();
}

int32_t SherpaOnnxOfflineTtsNumSpeakers(const SherpaOnnxOfflineTts *tts) {
  return tts->impl->NumSpeakers();
}

const char *SherpaOnnxOfflineTtsLang(const SherpaOnnxOfflineTts *tts) {
  std::string lang = tts->impl->Lang();
  return CopyString(lang);
}

void SherpaOnnxDestroyOfflineTtsLang(const char *s) {
  if (!s) return;
  delete[] s;
}

static const SherpaOnnxGeneratedAudio *SherpaOnnxOfflineTtsGenerateInternal(
    const SherpaOnnxOfflineTts *tts, const char *text, int32_t sid, float speed,
    std::function<int32_t(const float *, int32_t, float)> callback) {
  sherpa_onnx::GenerationConfig config;
  config.sid = sid;
  config.speed = speed;

  sherpa_onnx::GeneratedAudio audio =
      tts->impl->Generate(text, config, callback);

  if (audio.samples.empty()) {
    return nullptr;
  }

  SherpaOnnxGeneratedAudio *ans = new SherpaOnnxGeneratedAudio;

  float *samples = new float[audio.samples.size()];
  std::copy(audio.samples.begin(), audio.samples.end(), samples);

  ans->samples = samples;
  ans->n = audio.samples.size();
  ans->sample_rate = audio.sample_rate;

  return ans;
}

// Sentence lengths must all be > 0: a non-positive n makes p + n a reversed
// range, which is undefined behavior in the vector range constructor below.
static bool ValidateSentenceLens(const int32_t *lens, int32_t num_sentences,
                                 const char *name) {
  for (int32_t i = 0; i != num_sentences; ++i) {
    if (lens[i] <= 0) {
      SHERPA_ONNX_LOGE("%s_lens[%d] = %d. It must be > 0", name, i, lens[i]);
      return false;
    }
  }
  return true;
}

static const SherpaOnnxGeneratedAudio *SherpaOnnxOfflineTtsGenerateInternal(
    const SherpaOnnxOfflineTts *tts, const char *text,
    const SherpaOnnxGenerationConfig *config,
    std::function<int32_t(const float *, int32_t, float)> callback) {
  // phoneme_codepoints and tokens are mutually exclusive. Validate them
  // before doing any work. Neither being set is fine: the caller may rely on
  // text plus a lexicon.
  bool has_phoneme_codepoints = config->phoneme_codepoints &&
                                config->phoneme_codepoints_lens &&
                                config->phoneme_codepoints_num_sentences > 0;
  bool has_tokens =
      config->tokens && config->tokens_lens && config->tokens_num_sentences > 0;

  if (has_phoneme_codepoints && has_tokens) {
    SHERPA_ONNX_LOGE(
        "Both phoneme_codepoints and tokens are given. Please set only one of "
        "them.");
    return nullptr;
  }

  sherpa_onnx::GenerationConfig cfg;
  if (config->reference_audio) {
    if (config->reference_audio_len <= 0) {
      SHERPA_ONNX_LOGE("Invalid reference audio len: %d",
                       config->reference_audio_len);
      return nullptr;
    }

    cfg.reference_audio.assign(
        config->reference_audio,
        config->reference_audio + config->reference_audio_len);
  }

  cfg.silence_scale = SHERPA_ONNX_OR(config->silence_scale, 0.2);
  cfg.speed = SHERPA_ONNX_OR(config->speed, 1.0);
  cfg.sid = config->sid;

  cfg.reference_sample_rate = config->reference_sample_rate;

  cfg.reference_text = SHERPA_ONNX_OR(config->reference_text, "");
  cfg.num_steps = SHERPA_ONNX_OR(config->num_steps, 5);

  if (config->extra && !std::string(config->extra).empty()) {
    try {
      auto json = nlohmann::json::parse(config->extra);
      for (auto &[k, v] : json.items()) {
        std::string val = v.is_string() ? v.get<std::string>() : v.dump();
        cfg.extra.insert_or_assign(std::string(k), std::move(val));
      }
    } catch (const nlohmann::json::parse_error &e) {
      SHERPA_ONNX_LOGE("Failed to parse extra JSON: '%s'", e.what());
      SHERPA_ONNX_LOGE("Ignore the extra opt");
    }
  }

  // phoneme_codepoints and tokens are flattened; unflatten them here.
  if (has_phoneme_codepoints) {
    if (!ValidateSentenceLens(config->phoneme_codepoints_lens,
                              config->phoneme_codepoints_num_sentences,
                              "phoneme_codepoints")) {
      return nullptr;
    }

    cfg.phoneme_codepoints.reserve(config->phoneme_codepoints_num_sentences);
    const int32_t *p = config->phoneme_codepoints;
    for (int32_t i = 0; i != config->phoneme_codepoints_num_sentences; ++i) {
      int32_t n = config->phoneme_codepoints_lens[i];
      cfg.phoneme_codepoints.emplace_back(p, p + n);
      p += n;
    }
  }

  if (has_tokens) {
    if (!ValidateSentenceLens(config->tokens_lens, config->tokens_num_sentences,
                              "tokens")) {
      return nullptr;
    }

    cfg.tokens.reserve(config->tokens_num_sentences);
    const char *const *p = config->tokens;
    for (int32_t i = 0; i != config->tokens_num_sentences; ++i) {
      int32_t n = config->tokens_lens[i];
      std::vector<std::string> sentence;
      sentence.reserve(n);
      for (int32_t k = 0; k != n; ++k) {
        // A C caller may legitimately pass a NULL entry here; constructing
        // std::string from nullptr is undefined behaviour.
        sentence.emplace_back(p[k] != nullptr ? p[k] : "");
      }
      cfg.tokens.push_back(std::move(sentence));
      p += n;
    }
  }

  sherpa_onnx::GeneratedAudio audio = tts->impl->Generate(text, cfg, callback);

  if (audio.samples.empty()) {
    return nullptr;
  }

  SherpaOnnxGeneratedAudio *ans = new SherpaOnnxGeneratedAudio;

  float *samples = new float[audio.samples.size()];
  std::copy(audio.samples.begin(), audio.samples.end(), samples);

  ans->samples = samples;
  ans->n = audio.samples.size();
  ans->sample_rate = audio.sample_rate;

  return ans;
}

const SherpaOnnxGeneratedAudio *SherpaOnnxOfflineTtsGenerate(
    const SherpaOnnxOfflineTts *tts, const char *text, int32_t sid,
    float speed) {
  if (!tts) {
    SHERPA_ONNX_LOGE("tts is nullptr");
    return nullptr;
  }

  if (!text) {
    SHERPA_ONNX_LOGE("text is nullptr");
    return nullptr;
  }

  return SherpaOnnxOfflineTtsGenerateInternal(tts, text, sid, speed, nullptr);
}

const SherpaOnnxGeneratedAudio *SherpaOnnxOfflineTtsGenerateWithCallback(
    const SherpaOnnxOfflineTts *tts, const char *text, int32_t sid, float speed,
    SherpaOnnxGeneratedAudioCallback callback) {
  if (!tts) {
    SHERPA_ONNX_LOGE("tts is nullptr");
    return nullptr;
  }

  if (!text) {
    SHERPA_ONNX_LOGE("text is nullptr");
    return nullptr;
  }

  if (callback) {
    auto wrapper = [callback](const float *samples, int32_t n,
                              float /*progress*/) {
      return callback(samples, n);
    };

    return SherpaOnnxOfflineTtsGenerateInternal(tts, text, sid, speed,
                                                std::move(wrapper));
  } else {
    return SherpaOnnxOfflineTtsGenerateInternal(tts, text, sid, speed, nullptr);
  }
}

const SherpaOnnxGeneratedAudio *
SherpaOnnxOfflineTtsGenerateWithProgressCallback(
    const SherpaOnnxOfflineTts *tts, const char *text, int32_t sid, float speed,
    SherpaOnnxGeneratedAudioProgressCallback callback) {
  if (!tts) {
    SHERPA_ONNX_LOGE("tts is nullptr");
    return nullptr;
  }

  if (!text) {
    SHERPA_ONNX_LOGE("text is nullptr");
    return nullptr;
  }

  if (callback) {
    auto wrapper = [callback](const float *samples, int32_t n, float progress) {
      return callback(samples, n, progress);
    };
    return SherpaOnnxOfflineTtsGenerateInternal(tts, text, sid, speed,
                                                std::move(wrapper));
  } else {
    return SherpaOnnxOfflineTtsGenerateInternal(tts, text, sid, speed, nullptr);
  }
}

const SherpaOnnxGeneratedAudio *
SherpaOnnxOfflineTtsGenerateWithProgressCallbackWithArg(
    const SherpaOnnxOfflineTts *tts, const char *text, int32_t sid, float speed,
    SherpaOnnxGeneratedAudioProgressCallbackWithArg callback, void *arg) {
  if (!tts) {
    SHERPA_ONNX_LOGE("tts is nullptr");
    return nullptr;
  }

  if (!text) {
    SHERPA_ONNX_LOGE("text is nullptr");
    return nullptr;
  }

  if (callback) {
    auto wrapper = [callback, arg](const float *samples, int32_t n,
                                   float progress) {
      return callback(samples, n, progress, arg);
    };
    return SherpaOnnxOfflineTtsGenerateInternal(tts, text, sid, speed,
                                                std::move(wrapper));
  } else {
    return SherpaOnnxOfflineTtsGenerateInternal(tts, text, sid, speed, nullptr);
  }
}

const SherpaOnnxGeneratedAudio *SherpaOnnxOfflineTtsGenerateWithCallbackWithArg(
    const SherpaOnnxOfflineTts *tts, const char *text, int32_t sid, float speed,
    SherpaOnnxGeneratedAudioCallbackWithArg callback, void *arg) {
  if (!tts) {
    SHERPA_ONNX_LOGE("tts is nullptr");
    return nullptr;
  }

  if (!text) {
    SHERPA_ONNX_LOGE("text is nullptr");
    return nullptr;
  }

  if (callback) {
    auto wrapper = [callback, arg](const float *samples, int32_t n,
                                   float /*progress*/) {
      return callback(samples, n, arg);
    };

    return SherpaOnnxOfflineTtsGenerateInternal(tts, text, sid, speed,
                                                std::move(wrapper));
  } else {
    return SherpaOnnxOfflineTtsGenerateInternal(tts, text, sid, speed, nullptr);
  }
}

const SherpaOnnxGeneratedAudio *SherpaOnnxOfflineTtsGenerateWithZipvoice(
    const SherpaOnnxOfflineTts *tts, const char *text, const char *prompt_text,
    const float *prompt_samples, int32_t n_prompt, int32_t prompt_sr,
    float speed, int32_t num_steps) {
  if (!tts) {
    SHERPA_ONNX_LOGE("tts is nullptr");
    return nullptr;
  }

  if (!text) {
    SHERPA_ONNX_LOGE("text is nullptr");
    return nullptr;
  }

  if (!prompt_text) {
    SHERPA_ONNX_LOGE("prompt_text is nullptr");
    return nullptr;
  }

  if (!prompt_samples) {
    SHERPA_ONNX_LOGE("prompt_samples is nullptr");
    return nullptr;
  }

  std::string text_s = text;
  std::string ptext_s = prompt_text;

  std::vector<float> prompt_vec;
  if (n_prompt > 0) {
    prompt_vec.assign(prompt_samples,
                      prompt_samples + static_cast<size_t>(n_prompt));
  }

  sherpa_onnx::GenerationConfig config;
  config.speed = speed;
  config.reference_audio = std::move(prompt_vec);
  config.reference_sample_rate = prompt_sr;
  config.reference_text = ptext_s;
  config.num_steps = num_steps;

  auto out = tts->impl->Generate(text_s, config, /*callback=*/nullptr);

  if (out.samples.empty()) {
    return nullptr;
  }

  auto *ans = new SherpaOnnxGeneratedAudio;
  ans->sample_rate = static_cast<int32_t>(out.sample_rate);
  ans->n = static_cast<int32_t>(out.samples.size());

  float *buf = new float[out.samples.size()];
  std::copy(out.samples.begin(), out.samples.end(), buf);
  ans->samples = buf;

  return ans;
}

const SherpaOnnxGeneratedAudio *SherpaOnnxOfflineTtsGenerateWithConfig(
    const SherpaOnnxOfflineTts *tts, const char *text,
    const SherpaOnnxGenerationConfig *config,
    SherpaOnnxGeneratedAudioProgressCallbackWithArg callback, void *arg) {
  if (!tts) {
    SHERPA_ONNX_LOGE("tts is nullptr");
    return nullptr;
  }

  if (!text) {
    SHERPA_ONNX_LOGE("text is nullptr");
    return nullptr;
  }

  if (!config) {
    SHERPA_ONNX_LOGE("config is nullptr");
    return nullptr;
  }

  if (callback) {
    auto wrapper = [callback, arg](const float *samples, int32_t n,
                                   float progress) {
      return callback(samples, n, progress, arg);
    };

    return SherpaOnnxOfflineTtsGenerateInternal(tts, text, config,
                                                std::move(wrapper));
  } else {
    return SherpaOnnxOfflineTtsGenerateInternal(tts, text, config, nullptr);
  }
}

void SherpaOnnxDestroyOfflineTtsGeneratedAudio(
    const SherpaOnnxGeneratedAudio *p) {
  if (p) {
    delete[] p->samples;
    delete p;
  }
}
#else
const SherpaOnnxOfflineTts *SherpaOnnxCreateOfflineTts(
    const SherpaOnnxOfflineTtsConfig *config) {
  SHERPA_ONNX_LOGE("TTS is not enabled. Please rebuild sherpa-onnx");
  return nullptr;
}

void SherpaOnnxDestroyOfflineTts(const SherpaOnnxOfflineTts *tts) {
  SHERPA_ONNX_LOGE("TTS is not enabled. Please rebuild sherpa-onnx");
}

int32_t SherpaOnnxOfflineTtsSampleRate(const SherpaOnnxOfflineTts *tts) {
  SHERPA_ONNX_LOGE("TTS is not enabled. Please rebuild sherpa-onnx");
  return 0;
}

int32_t SherpaOnnxOfflineTtsNumSpeakers(const SherpaOnnxOfflineTts *tts) {
  SHERPA_ONNX_LOGE("TTS is not enabled. Please rebuild sherpa-onnx");
  return 0;
}

const char *SherpaOnnxOfflineTtsLang(const SherpaOnnxOfflineTts *tts) {
  SHERPA_ONNX_LOGE("TTS is not enabled. Please rebuild sherpa-onnx");
  return CopyString("");
}

void SherpaOnnxDestroyOfflineTtsLang(const char *s) {
  if (!s) return;
  delete[] s;
}

const SherpaOnnxGeneratedAudio *SherpaOnnxOfflineTtsGenerate(
    const SherpaOnnxOfflineTts *tts, const char *text, int32_t sid,
    float speed) {
  SHERPA_ONNX_LOGE("TTS is not enabled. Please rebuild sherpa-onnx");
  return nullptr;
}

const SherpaOnnxGeneratedAudio *SherpaOnnxOfflineTtsGenerateWithCallback(
    const SherpaOnnxOfflineTts *tts, const char *text, int32_t sid, float speed,
    SherpaOnnxGeneratedAudioCallback callback) {
  SHERPA_ONNX_LOGE("TTS is not enabled. Please rebuild sherpa-onnx");
  return nullptr;
}

const SherpaOnnxGeneratedAudio *
SherpaOnnxOfflineTtsGenerateWithProgressCallback(
    const SherpaOnnxOfflineTts *tts, const char *text, int32_t sid, float speed,
    SherpaOnnxGeneratedAudioProgressCallback callback) {
  SHERPA_ONNX_LOGE("TTS is not enabled. Please rebuild sherpa-onnx");
  return nullptr;
}

const SherpaOnnxGeneratedAudio *
SherpaOnnxOfflineTtsGenerateWithProgressCallbackWithArg(
    const SherpaOnnxOfflineTts *tts, const char *text, int32_t sid, float speed,
    SherpaOnnxGeneratedAudioProgressCallbackWithArg callback, void *arg) {
  SHERPA_ONNX_LOGE("TTS is not enabled. Please rebuild sherpa-onnx");
  return nullptr;
}

const SherpaOnnxGeneratedAudio *SherpaOnnxOfflineTtsGenerateWithCallbackWithArg(
    const SherpaOnnxOfflineTts *tts, const char *text, int32_t sid, float speed,
    SherpaOnnxGeneratedAudioCallbackWithArg callback, void *arg) {
  SHERPA_ONNX_LOGE("TTS is not enabled. Please rebuild sherpa-onnx");
  return nullptr;
}

const SherpaOnnxGeneratedAudio *SherpaOnnxOfflineTtsGenerateWithZipvoice(
    const SherpaOnnxOfflineTts *tts, const char *text, const char *prompt_text,
    const float *prompt_samples, int32_t n_prompt, int32_t prompt_sr,
    float speed, int32_t num_steps) {
  SHERPA_ONNX_LOGE("TTS is not enabled. Please rebuild sherpa-onnx");
  return nullptr;
}

const SherpaOnnxGeneratedAudio *SherpaOnnxOfflineTtsGenerateWithConfig(
    const SherpaOnnxOfflineTts *tts, const char *text,
    const SherpaOnnxGenerationConfig *config,
    SherpaOnnxGeneratedAudioProgressCallbackWithArg callback, void *arg) {
  SHERPA_ONNX_LOGE("TTS is not enabled. Please rebuild sherpa-onnx");
  return nullptr;
}

void SherpaOnnxDestroyOfflineTtsGeneratedAudio(
    const SherpaOnnxGeneratedAudio *p) {
  SHERPA_ONNX_LOGE("TTS is not enabled. Please rebuild sherpa-onnx");
}
#endif  // SHERPA_ONNX_ENABLE_TTS == 1

int32_t SherpaOnnxWriteWave(const float *samples, int32_t n,
                            int32_t sample_rate, const char *filename) {
  return sherpa_onnx::WriteWave(filename, sample_rate, samples, n);
}

int64_t SherpaOnnxWaveFileSize(int32_t n_samples) {
  return sherpa_onnx::WaveFileSize(n_samples);
}

void SherpaOnnxWriteWaveToBuffer(const float *samples, int32_t n,
                                 int32_t sample_rate, char *buffer) {
  sherpa_onnx::WriteWave(buffer, sample_rate, samples, n);
}

int32_t SherpaOnnxWriteWaveMultiChannel(const float *const *samples, int32_t n,
                                        int32_t sample_rate,
                                        int32_t num_channels,
                                        const char *filename) {
  return sherpa_onnx::WriteWaveMultiChannel(filename, sample_rate, samples,
                                            num_channels, n);
}

const SherpaOnnxWave *SherpaOnnxReadWave(const char *filename) {
  int32_t sample_rate = -1;
  bool is_ok = false;
  std::vector<float> samples =
      sherpa_onnx::ReadWave(filename, &sample_rate, &is_ok);
  if (!is_ok) {
    return nullptr;
  }

  float *c_samples = new float[samples.size()];
  std::copy(samples.begin(), samples.end(), c_samples);

  SherpaOnnxWave *wave = new SherpaOnnxWave;
  wave->samples = c_samples;
  wave->sample_rate = sample_rate;
  wave->num_samples = samples.size();
  return wave;
}

const SherpaOnnxWave *SherpaOnnxReadWaveFromBinaryData(const char *data,
                                                       int32_t n) {
  if (!data || n <= 0) {
    return nullptr;
  }

  int32_t sample_rate = -1;
  bool is_ok = false;

  std::istringstream is(std::string(data, n));

  std::vector<float> samples = sherpa_onnx::ReadWave(is, &sample_rate, &is_ok);
  if (!is_ok) {
    return nullptr;
  }

  float *c_samples = new float[samples.size()];
  std::copy(samples.begin(), samples.end(), c_samples);

  SherpaOnnxWave *wave = new SherpaOnnxWave;
  wave->samples = c_samples;
  wave->sample_rate = sample_rate;
  wave->num_samples = samples.size();
  return wave;
}

void SherpaOnnxFreeWave(const SherpaOnnxWave *wave) {
  if (wave) {
    delete[] wave->samples;
    delete wave;
  }
}

struct SherpaOnnxMultiChannelWaveInternal : SherpaOnnxMultiChannelWave {
  std::vector<float> flat_samples;
  std::vector<const float *> channel_ptrs;
};

const SherpaOnnxMultiChannelWave *SherpaOnnxReadWaveMultiChannel(
    const char *filename) {
  int32_t sample_rate = -1;
  bool is_ok = false;

  auto samples_2d =
      sherpa_onnx::ReadWaveMultiChannel(filename, &sample_rate, &is_ok);

  if (!is_ok || samples_2d.empty()) {
    return nullptr;
  }

  int32_t num_channels = static_cast<int32_t>(samples_2d.size());
  int32_t num_samples = static_cast<int32_t>(samples_2d[0].size());

  auto *w = new SherpaOnnxMultiChannelWaveInternal();

  w->flat_samples.reserve(num_channels * num_samples);
  for (const auto &channel : samples_2d) {
    w->flat_samples.insert(w->flat_samples.end(), channel.begin(),
                           channel.end());
  }

  w->channel_ptrs.resize(num_channels);
  for (int32_t c = 0; c != num_channels; ++c) {
    w->channel_ptrs[c] = w->flat_samples.data() + (c * num_samples);
  }

  w->samples = w->channel_ptrs.data();
  w->num_channels = num_channels;
  w->num_samples = num_samples;
  w->sample_rate = sample_rate;

  return w;
}

void SherpaOnnxFreeMultiChannelWave(const SherpaOnnxMultiChannelWave *wave) {
  if (wave) {
    delete static_cast<const SherpaOnnxMultiChannelWaveInternal *>(wave);
  }
}

struct SherpaOnnxSpokenLanguageIdentification {
  std::unique_ptr<sherpa_onnx::SpokenLanguageIdentification> impl;
};

const SherpaOnnxSpokenLanguageIdentification *
SherpaOnnxCreateSpokenLanguageIdentification(
    const SherpaOnnxSpokenLanguageIdentificationConfig *config) {
  sherpa_onnx::SpokenLanguageIdentificationConfig slid_config;
  slid_config.whisper.encoder = SHERPA_ONNX_OR(config->whisper.encoder, "");
  slid_config.whisper.decoder = SHERPA_ONNX_OR(config->whisper.decoder, "");
  slid_config.whisper.tail_paddings =
      SHERPA_ONNX_OR(config->whisper.tail_paddings, -1);
  slid_config.num_threads = GetNumThreads(config->num_threads);
  slid_config.debug = config->debug;
  slid_config.provider = SHERPA_ONNX_OR(config->provider, "cpu");
  if (slid_config.provider.empty()) {
    slid_config.provider = "cpu";
  }

  if (slid_config.debug) {
#if __OHOS__
    SHERPA_ONNX_LOGE("%{public}s\n", slid_config.ToString().c_str());
#else
    SHERPA_ONNX_LOGE("%s\n", slid_config.ToString().c_str());
#endif
  }

  if (!slid_config.Validate()) {
    SHERPA_ONNX_LOGE("Errors in config");
    return nullptr;
  }

  SherpaOnnxSpokenLanguageIdentification *slid =
      new SherpaOnnxSpokenLanguageIdentification;
  try {
    slid->impl = std::make_unique<sherpa_onnx::SpokenLanguageIdentification>(
        slid_config);
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to create SpokenLanguageIdentification: %s",
                     e.what());
    delete slid;
    return nullptr;
  }

  return slid;
}

void SherpaOnnxDestroySpokenLanguageIdentification(
    const SherpaOnnxSpokenLanguageIdentification *slid) {
  if (!slid) return;
  delete slid;
}

SherpaOnnxOfflineStream *
SherpaOnnxSpokenLanguageIdentificationCreateOfflineStream(
    const SherpaOnnxSpokenLanguageIdentification *slid) {
  SherpaOnnxOfflineStream *stream =
      new SherpaOnnxOfflineStream(slid->impl->CreateStream());
  return stream;
}

const SherpaOnnxSpokenLanguageIdentificationResult *
SherpaOnnxSpokenLanguageIdentificationCompute(
    const SherpaOnnxSpokenLanguageIdentification *slid,
    const SherpaOnnxOfflineStream *s) {
  std::string lang = slid->impl->Compute(s->impl.get());
  SherpaOnnxSpokenLanguageIdentificationResult *r =
      new SherpaOnnxSpokenLanguageIdentificationResult;
  r->lang = CopyString(lang);
  return r;
}

void SherpaOnnxDestroySpokenLanguageIdentificationResult(
    const SherpaOnnxSpokenLanguageIdentificationResult *r) {
  if (r) {
    delete[] r->lang;
    delete r;
  }
}

struct SherpaOnnxSpeakerEmbeddingExtractor {
  std::unique_ptr<sherpa_onnx::SpeakerEmbeddingExtractor> impl;
};

static sherpa_onnx::SpeakerEmbeddingExtractorConfig
GetSpeakerEmbeddingExtractorConfig(
    const SherpaOnnxSpeakerEmbeddingExtractorConfig *config) {
  sherpa_onnx::SpeakerEmbeddingExtractorConfig c;
  c.model = SHERPA_ONNX_OR(config->model, "");

  c.num_threads = GetNumThreads(config->num_threads);
  c.debug = config->debug;
  c.provider = SHERPA_ONNX_OR(config->provider, "cpu");
  if (c.provider.empty()) {
    c.provider = "cpu";
  }

  if (config->debug) {
#if __OHOS__
    SHERPA_ONNX_LOGE("%{public}s\n", c.ToString().c_str());
#else
    SHERPA_ONNX_LOGE("%s\n", c.ToString().c_str());
#endif
  }

  return c;
}

const SherpaOnnxSpeakerEmbeddingExtractor *
SherpaOnnxCreateSpeakerEmbeddingExtractor(
    const SherpaOnnxSpeakerEmbeddingExtractorConfig *config) {
  auto c = GetSpeakerEmbeddingExtractorConfig(config);

  if (!c.Validate()) {
    SHERPA_ONNX_LOGE("Errors in config!");
    return nullptr;
  }

  auto p = new SherpaOnnxSpeakerEmbeddingExtractor;

  try {
    p->impl = std::make_unique<sherpa_onnx::SpeakerEmbeddingExtractor>(c);
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to create SpeakerEmbeddingExtractor: %s",
                     e.what());
    delete p;
    return nullptr;
  }

  return p;
}

void SherpaOnnxDestroySpeakerEmbeddingExtractor(
    const SherpaOnnxSpeakerEmbeddingExtractor *p) {
  if (!p) return;
  delete p;
}

int32_t SherpaOnnxSpeakerEmbeddingExtractorDim(
    const SherpaOnnxSpeakerEmbeddingExtractor *p) {
  return p->impl->Dim();
}

const SherpaOnnxOnlineStream *SherpaOnnxSpeakerEmbeddingExtractorCreateStream(
    const SherpaOnnxSpeakerEmbeddingExtractor *p) {
  SherpaOnnxOnlineStream *stream =
      new SherpaOnnxOnlineStream(p->impl->CreateStream());
  return stream;
}

int32_t SherpaOnnxSpeakerEmbeddingExtractorIsReady(
    const SherpaOnnxSpeakerEmbeddingExtractor *p,
    const SherpaOnnxOnlineStream *s) {
  return p->impl->IsReady(s->impl.get());
}

const float *SherpaOnnxSpeakerEmbeddingExtractorComputeEmbedding(
    const SherpaOnnxSpeakerEmbeddingExtractor *p,
    const SherpaOnnxOnlineStream *s) {
  std::vector<float> v = p->impl->Compute(s->impl.get());
  float *ans = new float[v.size()];
  std::copy(v.begin(), v.end(), ans);
  return ans;
}

void SherpaOnnxSpeakerEmbeddingExtractorDestroyEmbedding(const float *v) {
  if (!v) return;
  delete[] v;
}

struct SherpaOnnxSpeakerEmbeddingManager {
  std::unique_ptr<sherpa_onnx::SpeakerEmbeddingManager> impl;
};

const SherpaOnnxSpeakerEmbeddingManager *
SherpaOnnxCreateSpeakerEmbeddingManager(int32_t dim) {
  auto p = new SherpaOnnxSpeakerEmbeddingManager;
  p->impl = std::make_unique<sherpa_onnx::SpeakerEmbeddingManager>(dim);
  return p;
}

void SherpaOnnxDestroySpeakerEmbeddingManager(
    const SherpaOnnxSpeakerEmbeddingManager *p) {
  if (!p) return;
  delete p;
}

int32_t SherpaOnnxSpeakerEmbeddingManagerAdd(
    const SherpaOnnxSpeakerEmbeddingManager *p, const char *name,
    const float *v) {
  return p->impl->Add(name, v);
}

int32_t SherpaOnnxSpeakerEmbeddingManagerAddList(
    const SherpaOnnxSpeakerEmbeddingManager *p, const char *name,
    const float **v) {
  int32_t n = 0;
  auto q = v;
  while (q && q[0]) {
    ++n;
    ++q;
  }

  if (n == 0) {
    SHERPA_ONNX_LOGE("Empty embedding!");
    return 0;
  }

  std::vector<std::vector<float>> vec(n);
  int32_t dim = p->impl->Dim();

  for (int32_t i = 0; i != n; ++i) {
    vec[i] = std::vector<float>(v[i], v[i] + dim);
  }

  return p->impl->Add(name, vec);
}

int32_t SherpaOnnxSpeakerEmbeddingManagerAddListFlattened(
    const SherpaOnnxSpeakerEmbeddingManager *p, const char *name,
    const float *v, int32_t n) {
  std::vector<std::vector<float>> vec(n);

  int32_t dim = p->impl->Dim();

  for (int32_t i = 0; i != n; ++i, v += dim) {
    vec[i] = std::vector<float>(v, v + dim);
  }

  return p->impl->Add(name, vec);
}

int32_t SherpaOnnxSpeakerEmbeddingManagerRemove(
    const SherpaOnnxSpeakerEmbeddingManager *p, const char *name) {
  return p->impl->Remove(name);
}

const char *SherpaOnnxSpeakerEmbeddingManagerSearch(
    const SherpaOnnxSpeakerEmbeddingManager *p, const float *v,
    float threshold) {
  auto r = p->impl->Search(v, threshold);
  if (r.empty()) {
    return nullptr;
  }

  return CopyString(r);
}

void SherpaOnnxSpeakerEmbeddingManagerFreeSearch(const char *name) {
  if (!name) return;
  delete[] name;
}

const SherpaOnnxSpeakerEmbeddingManagerBestMatchesResult *
SherpaOnnxSpeakerEmbeddingManagerGetBestMatches(
    const SherpaOnnxSpeakerEmbeddingManager *p, const float *v, float threshold,
    int32_t n) {
  auto matches = p->impl->GetBestMatches(v, threshold, n);

  if (matches.empty()) {
    return nullptr;
  }

  auto resultMatches =
      new SherpaOnnxSpeakerEmbeddingManagerSpeakerMatch[matches.size()];
  for (int i = 0; i < matches.size(); ++i) {
    resultMatches[i].score = matches[i].score;

    resultMatches[i].name = CopyString(matches[i].name);
  }

  auto *result = new SherpaOnnxSpeakerEmbeddingManagerBestMatchesResult();
  result->count = matches.size();
  result->matches = resultMatches;

  return result;
}

void SherpaOnnxSpeakerEmbeddingManagerFreeBestMatches(
    const SherpaOnnxSpeakerEmbeddingManagerBestMatchesResult *r) {
  if (r == nullptr) {
    return;
  }

  for (int32_t i = 0; i < r->count; ++i) {
    delete[] r->matches[i].name;
  }
  delete[] r->matches;
  delete r;
}

int32_t SherpaOnnxSpeakerEmbeddingManagerVerify(
    const SherpaOnnxSpeakerEmbeddingManager *p, const char *name,
    const float *v, float threshold) {
  return p->impl->Verify(name, v, threshold);
}

int32_t SherpaOnnxSpeakerEmbeddingManagerContains(
    const SherpaOnnxSpeakerEmbeddingManager *p, const char *name) {
  return p->impl->Contains(name);
}

int32_t SherpaOnnxSpeakerEmbeddingManagerNumSpeakers(
    const SherpaOnnxSpeakerEmbeddingManager *p) {
  return p->impl->NumSpeakers();
}

int32_t SherpaOnnxSpeakerEmbeddingManagerDim(
    const SherpaOnnxSpeakerEmbeddingManager *p) {
  return p->impl->Dim();
}

const char *const *SherpaOnnxSpeakerEmbeddingManagerGetAllSpeakers(
    const SherpaOnnxSpeakerEmbeddingManager *manager) {
  std::vector<std::string> all_speakers = manager->impl->GetAllSpeakers();
  int32_t num_speakers = all_speakers.size();
  char **p = new char *[num_speakers + 1];
  p[num_speakers] = nullptr;

  int32_t i = 0;
  for (const auto &name : all_speakers) {
    p[i] = CopyString(name);

    i += 1;
  }
  return p;
}

void SherpaOnnxSpeakerEmbeddingManagerFreeAllSpeakers(
    const char *const *names) {
  auto p = names;

  while (p && p[0]) {
    delete[] p[0];
    ++p;
  }

  delete[] names;
}

const float *SherpaOnnxSpeakerEmbeddingManagerGetEmbedding(
    const SherpaOnnxSpeakerEmbeddingManager *p, const char *name) {
  if (!p || !name) {
    return nullptr;
  }

  std::vector<float> embedding = p->impl->GetEmbedding(name);
  if (embedding.empty()) {
    return nullptr;
  }

  float *ans = new float[embedding.size()];
  std::copy(embedding.begin(), embedding.end(), ans);
  return ans;
}

void SherpaOnnxSpeakerEmbeddingManagerDestroyEmbedding(const float *v) {
  if (!v) return;
  delete[] v;
}

struct SherpaOnnxAudioTagging {
  std::unique_ptr<sherpa_onnx::AudioTagging> impl;
};

const SherpaOnnxAudioTagging *SherpaOnnxCreateAudioTagging(
    const SherpaOnnxAudioTaggingConfig *config) {
  sherpa_onnx::AudioTaggingConfig ac;
  ac.model.zipformer.model = SHERPA_ONNX_OR(config->model.zipformer.model, "");
  ac.model.ced = SHERPA_ONNX_OR(config->model.ced, "");
  ac.model.num_threads = GetNumThreads(config->model.num_threads);
  ac.model.debug = config->model.debug;
  ac.model.provider = SHERPA_ONNX_OR(config->model.provider, "cpu");
  if (ac.model.provider.empty()) {
    ac.model.provider = "cpu";
  }

  ac.labels = SHERPA_ONNX_OR(config->labels, "");
  ac.top_k = SHERPA_ONNX_OR(config->top_k, 5);

  if (ac.model.debug) {
#if __OHOS__
    SHERPA_ONNX_LOGE("%{public}s\n", ac.ToString().c_str());
#else
    SHERPA_ONNX_LOGE("%s\n", ac.ToString().c_str());
#endif
  }

  if (!ac.Validate()) {
    SHERPA_ONNX_LOGE("Errors in config");
    return nullptr;
  }

  SherpaOnnxAudioTagging *tagger = new SherpaOnnxAudioTagging;
  try {
    tagger->impl = std::make_unique<sherpa_onnx::AudioTagging>(ac);
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to create AudioTagging: %s", e.what());
    delete tagger;
    return nullptr;
  }

  return tagger;
}

void SherpaOnnxDestroyAudioTagging(const SherpaOnnxAudioTagging *tagger) {
  if (!tagger) return;
  delete tagger;
}

const SherpaOnnxOfflineStream *SherpaOnnxAudioTaggingCreateOfflineStream(
    const SherpaOnnxAudioTagging *tagger) {
  const SherpaOnnxOfflineStream *stream =
      new SherpaOnnxOfflineStream(tagger->impl->CreateStream());
  return stream;
}

const SherpaOnnxAudioEvent *const *SherpaOnnxAudioTaggingCompute(
    const SherpaOnnxAudioTagging *tagger, const SherpaOnnxOfflineStream *s,
    int32_t top_k) {
  std::vector<sherpa_onnx::AudioEvent> events =
      tagger->impl->Compute(s->impl.get(), top_k);

  int32_t n = static_cast<int32_t>(events.size());
  SherpaOnnxAudioEvent **ans = new SherpaOnnxAudioEvent *[n + 1];
  ans[n] = nullptr;

  int32_t i = 0;
  for (const auto &e : events) {
    SherpaOnnxAudioEvent *p = new SherpaOnnxAudioEvent;

    p->name = CopyString(e.name);

    p->index = e.index;
    p->prob = e.prob;

    ans[i] = p;
    i += 1;
  }

  return ans;
}

void SherpaOnnxAudioTaggingFreeResults(
    const SherpaOnnxAudioEvent *const *events) {
  auto p = events;

  while (p && *p) {
    auto e = *p;

    delete[] e->name;
    delete e;

    ++p;
  }

  delete[] events;
}

struct SherpaOnnxOfflinePunctuation {
  std::unique_ptr<sherpa_onnx::OfflinePunctuation> impl;
};

static sherpa_onnx::OfflinePunctuationConfig GetOfflinePunctuationConfig(
    const SherpaOnnxOfflinePunctuationConfig *config) {
  sherpa_onnx::OfflinePunctuationConfig c;
  c.model.ct_transformer = SHERPA_ONNX_OR(config->model.ct_transformer, "");
  c.model.num_threads = GetNumThreads(config->model.num_threads);
  c.model.debug = config->model.debug;
  c.model.provider = SHERPA_ONNX_OR(config->model.provider, "cpu");
  if (c.model.provider.empty()) {
    c.model.provider = "cpu";
  }

  if (config->model.debug) {
#if __OHOS__
    SHERPA_ONNX_LOGE("%{public}s\n", c.ToString().c_str());
#else
    SHERPA_ONNX_LOGE("%s\n", c.ToString().c_str());
#endif
  }

  return c;
}

const SherpaOnnxOfflinePunctuation *SherpaOnnxCreateOfflinePunctuation(
    const SherpaOnnxOfflinePunctuationConfig *config) {
  if (config == nullptr) {
    return nullptr;
  }

  auto c = GetOfflinePunctuationConfig(config);

  if (!c.Validate()) {
    SHERPA_ONNX_LOGE("Errors in config");
    return nullptr;
  }

  SherpaOnnxOfflinePunctuation *punct = new SherpaOnnxOfflinePunctuation;
  try {
    punct->impl = std::make_unique<sherpa_onnx::OfflinePunctuation>(c);
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to create OfflinePunctuation: %s", e.what());
    delete punct;
    return nullptr;
  }

  return punct;
}

void SherpaOnnxDestroyOfflinePunctuation(
    const SherpaOnnxOfflinePunctuation *punct) {
  if (!punct) return;
  delete punct;
}

const char *SherpaOfflinePunctuationAddPunct(
    const SherpaOnnxOfflinePunctuation *punct, const char *text) {
  if (!punct || !text) return nullptr;
  std::string text_with_punct = punct->impl->AddPunctuation(text);

  return CopyString(text_with_punct);
}

void SherpaOfflinePunctuationFreeText(const char *text) {
  if (!text) return;
  delete[] text;
}

struct SherpaOnnxOnlinePunctuation {
  std::unique_ptr<sherpa_onnx::OnlinePunctuation> impl;
};

static sherpa_onnx::OnlinePunctuationConfig GetOnlinePunctuationConfig(
    const SherpaOnnxOnlinePunctuationConfig *config) {
  sherpa_onnx::OnlinePunctuationConfig punctuation_config;
  punctuation_config.model.cnn_bilstm =
      SHERPA_ONNX_OR(config->model.cnn_bilstm, "");
  punctuation_config.model.bpe_vocab =
      SHERPA_ONNX_OR(config->model.bpe_vocab, "");
  punctuation_config.model.num_threads =
      GetNumThreads(config->model.num_threads);
  punctuation_config.model.debug = config->model.debug;
  punctuation_config.model.provider =
      SHERPA_ONNX_OR(config->model.provider, "cpu");

  if (config->model.debug) {
#if __OHOS__
    auto str_vec = sherpa_onnx::SplitString(punctuation_config.ToString(), 128);
    for (const auto &s : str_vec) {
      SHERPA_ONNX_LOGE("%{public}s\n", s.c_str());
      SHERPA_ONNX_LOGE("%s\n", s.c_str());
    }
#else
    SHERPA_ONNX_LOGE("%s", punctuation_config.ToString().c_str());
#endif
  }

  return punctuation_config;
}

const SherpaOnnxOnlinePunctuation *SherpaOnnxCreateOnlinePunctuation(
    const SherpaOnnxOnlinePunctuationConfig *config) {
  if (config == nullptr) {
    return nullptr;
  }

  auto punctuation_config = GetOnlinePunctuationConfig(config);
  if (!punctuation_config.Validate()) {
    SHERPA_ONNX_LOGE("Errors in config");
    return nullptr;
  }

  auto *p = new SherpaOnnxOnlinePunctuation;
  try {
    p->impl =
        std::make_unique<sherpa_onnx::OnlinePunctuation>(punctuation_config);
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to create OnlinePunctuation: %s", e.what());
    delete p;
    return nullptr;
  }
  return p;
}

void SherpaOnnxDestroyOnlinePunctuation(const SherpaOnnxOnlinePunctuation *p) {
  if (!p) return;
  delete p;
}

const char *SherpaOnnxOnlinePunctuationAddPunct(
    const SherpaOnnxOnlinePunctuation *punctuation, const char *text) {
  if (!punctuation || !text) return nullptr;

  try {
    std::string s = punctuation->impl->AddPunctuationWithCase(text);
    return CopyString(s);
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to add punctuation: %s", e.what());
    return nullptr;
  }
}

void SherpaOnnxOnlinePunctuationFreeText(const char *text) {
  if (!text) return;
  delete[] text;
}

struct SherpaOnnxLinearResampler {
  std::unique_ptr<sherpa_onnx::LinearResample> impl;
};

const SherpaOnnxLinearResampler *SherpaOnnxCreateLinearResampler(
    int32_t samp_rate_in_hz, int32_t samp_rate_out_hz, float filter_cutoff_hz,
    int32_t num_zeros) {
  if (samp_rate_in_hz <= 0 || samp_rate_out_hz <= 0) {
    SHERPA_ONNX_LOGE("Sample rates must be > 0. Given in=%d out=%d",
                     samp_rate_in_hz, samp_rate_out_hz);
    return nullptr;
  }
  if (num_zeros < 0) {
    SHERPA_ONNX_LOGE("num_zeros must be >= 0. Given %d", num_zeros);
    return nullptr;
  }
  if (filter_cutoff_hz == 0) {
    float min_freq = std::min(samp_rate_in_hz, samp_rate_out_hz);
    filter_cutoff_hz = 0.99f * 0.5f * min_freq;
  }

  if (num_zeros == 0) {
    num_zeros = 6;
  }

  SherpaOnnxLinearResampler *p = new SherpaOnnxLinearResampler;
  p->impl = std::make_unique<sherpa_onnx::LinearResample>(
      samp_rate_in_hz, samp_rate_out_hz, filter_cutoff_hz, num_zeros);

  return p;
}

void SherpaOnnxDestroyLinearResampler(const SherpaOnnxLinearResampler *p) {
  if (!p) return;
  delete p;
}

const SherpaOnnxResampleOut *SherpaOnnxLinearResamplerResample(
    const SherpaOnnxLinearResampler *p, const float *input, int32_t input_dim,
    int32_t flush) {
  if (!p) return nullptr;
  std::vector<float> o;
  p->impl->Resample(input, input_dim, flush, &o);

  float *s = new float[o.size()];
  std::copy(o.begin(), o.end(), s);

  SherpaOnnxResampleOut *ans = new SherpaOnnxResampleOut;
  ans->samples = s;
  ans->n = static_cast<int32_t>(o.size());

  return ans;
}

void SherpaOnnxLinearResamplerResampleFree(const SherpaOnnxResampleOut *p) {
  if (!p) return;
  delete[] p->samples;
  delete p;
}

int32_t SherpaOnnxLinearResamplerResampleGetInputSampleRate(
    const SherpaOnnxLinearResampler *p) {
  if (!p) return 0;
  return p->impl->GetInputSamplingRate();
}

int32_t SherpaOnnxLinearResamplerResampleGetOutputSampleRate(
    const SherpaOnnxLinearResampler *p) {
  if (!p) return 0;
  return p->impl->GetOutputSamplingRate();
}

void SherpaOnnxLinearResamplerReset(const SherpaOnnxLinearResampler *p) {
  if (!p) return;
  p->impl->Reset();
}

int32_t SherpaOnnxFileExists(const char *filename) {
  return sherpa_onnx::FileExists(filename);
}

struct SherpaOnnxOfflineSpeechDenoiser {
  std::unique_ptr<sherpa_onnx::OfflineSpeechDenoiser> impl;
};

static const SherpaOnnxDenoisedAudio *CreateDenoisedAudio(
    const sherpa_onnx::DenoisedAudio &audio) {
  auto ans = new SherpaOnnxDenoisedAudio;

  float *denoised_samples = nullptr;
  if (!audio.samples.empty()) {
    denoised_samples = new float[audio.samples.size()];
    std::copy(audio.samples.begin(), audio.samples.end(), denoised_samples);
  }

  ans->samples = denoised_samples;
  ans->n = audio.samples.size();
  ans->sample_rate = audio.sample_rate;

  return ans;
}

static sherpa_onnx::OfflineSpeechDenoiserConfig GetOfflineSpeechDenoiserConfig(
    const SherpaOnnxOfflineSpeechDenoiserConfig *config) {
  sherpa_onnx::OfflineSpeechDenoiserConfig c;
  c.model.gtcrn.model = SHERPA_ONNX_OR(config->model.gtcrn.model, "");
  c.model.num_threads = GetNumThreads(config->model.num_threads);
  c.model.debug = config->model.debug;
  c.model.provider = SHERPA_ONNX_OR(config->model.provider, "cpu");
  c.model.dpdfnet.model = SHERPA_ONNX_OR(config->model.dpdfnet.model, "");
  c.model.dpdfnet.attenuation_limit_db =
      config->model.dpdfnet.attenuation_limit_db;
  c.model.voxlock.enroll_model =
      SHERPA_ONNX_OR(config->model.voxlock.enroll_model, "");
  c.model.voxlock.chunk_model =
      SHERPA_ONNX_OR(config->model.voxlock.chunk_model, "");
  c.model.voxlock.voice_sample =
      SHERPA_ONNX_OR(config->model.voxlock.voice_sample, "");

  if (c.model.debug) {
#if __OHOS__
    SHERPA_ONNX_LOGE("%{public}s\n", c.ToString().c_str());
#else
    SHERPA_ONNX_LOGE("%s\n", c.ToString().c_str());
#endif
  }

  return c;
}

const SherpaOnnxOfflineSpeechDenoiser *SherpaOnnxCreateOfflineSpeechDenoiser(
    const SherpaOnnxOfflineSpeechDenoiserConfig *config) {
  if (config == nullptr) {
    return nullptr;
  }

  auto sd_config = GetOfflineSpeechDenoiserConfig(config);

  if (!sd_config.Validate()) {
    SHERPA_ONNX_LOGE("Errors in config");
    return nullptr;
  }

  SherpaOnnxOfflineSpeechDenoiser *sd = new SherpaOnnxOfflineSpeechDenoiser;

  try {
    sd->impl = std::make_unique<sherpa_onnx::OfflineSpeechDenoiser>(sd_config);
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to create OfflineSpeechDenoiser: %s", e.what());
    delete sd;
    return nullptr;
  }

  return sd;
}

void SherpaOnnxDestroyOfflineSpeechDenoiser(
    const SherpaOnnxOfflineSpeechDenoiser *sd) {
  if (!sd) return;
  delete sd;
}

int32_t SherpaOnnxOfflineSpeechDenoiserGetSampleRate(
    const SherpaOnnxOfflineSpeechDenoiser *sd) {
  if (sd == nullptr) {
    return 0;
  }

  return sd->impl->GetSampleRate();
}

int32_t SherpaOnnxOfflineSpeechDenoiserSetVoiceSample(
    const SherpaOnnxOfflineSpeechDenoiser *sd, const float *samples, int32_t n,
    int32_t sample_rate) {
  if (sd == nullptr || sd->impl == nullptr) {
    return -1;
  }
  if (samples == nullptr && n > 0) {
    return -1;
  }

  try {
    return sd->impl->SetVoiceSample(samples, n, sample_rate) ? 0 : -1;
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to set voice sample: %s", e.what());
    return -1;
  }
}

const SherpaOnnxDenoisedAudio *SherpaOnnxOfflineSpeechDenoiserRun(
    const SherpaOnnxOfflineSpeechDenoiser *sd, const float *samples, int32_t n,
    int32_t sample_rate) {
  if (sd == nullptr) {
    return nullptr;
  }

  if (samples == nullptr && n > 0) {
    return nullptr;
  }

  auto audio = sd->impl->Run(samples, n, sample_rate);
  return CreateDenoisedAudio(audio);
}

void SherpaOnnxDestroyDenoisedAudio(const SherpaOnnxDenoisedAudio *p) {
  if (!p) return;
  delete[] p->samples;
  delete p;
}

// =========================================================================
// Source separation
// =========================================================================

struct SherpaOnnxOfflineSourceSeparation {
  std::unique_ptr<sherpa_onnx::OfflineSourceSeparation> impl;
};

static sherpa_onnx::OfflineSourceSeparationConfig
GetOfflineSourceSeparationConfig(
    const SherpaOnnxOfflineSourceSeparationConfig *config) {
  sherpa_onnx::OfflineSourceSeparationConfig c;
  c.model.spleeter.vocals = SHERPA_ONNX_OR(config->model.spleeter.vocals, "");
  c.model.spleeter.accompaniment =
      SHERPA_ONNX_OR(config->model.spleeter.accompaniment, "");
  c.model.uvr.model = SHERPA_ONNX_OR(config->model.uvr.model, "");
  c.model.num_threads = GetNumThreads(config->model.num_threads);
  c.model.debug = config->model.debug;
  c.model.provider = SHERPA_ONNX_OR(config->model.provider, "cpu");

  if (c.model.debug) {
#if __OHOS__
    SHERPA_ONNX_LOGE("%{public}s\n", c.ToString().c_str());
#else
    SHERPA_ONNX_LOGE("%s\n", c.ToString().c_str());
#endif
  }

  return c;
}

const SherpaOnnxOfflineSourceSeparation *
SherpaOnnxCreateOfflineSourceSeparation(
    const SherpaOnnxOfflineSourceSeparationConfig *config) {
  if (config == nullptr) {
    return nullptr;
  }

  auto ss_config = GetOfflineSourceSeparationConfig(config);

  if (!ss_config.Validate()) {
    SHERPA_ONNX_LOGE("Errors in source separation config");
    return nullptr;
  }

  auto *ss = new SherpaOnnxOfflineSourceSeparation;
  try {
    ss->impl =
        std::make_unique<sherpa_onnx::OfflineSourceSeparation>(ss_config);
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to create OfflineSourceSeparation: %s", e.what());
    delete ss;
    return nullptr;
  }

  return ss;
}

void SherpaOnnxDestroyOfflineSourceSeparation(
    const SherpaOnnxOfflineSourceSeparation *ss) {
  if (!ss) return;
  delete ss;
}

int32_t SherpaOnnxOfflineSourceSeparationGetOutputSampleRate(
    const SherpaOnnxOfflineSourceSeparation *ss) {
  return ss ? ss->impl->GetOutputSampleRate() : 0;
}

int32_t SherpaOnnxOfflineSourceSeparationGetNumberOfStems(
    const SherpaOnnxOfflineSourceSeparation *ss) {
  return ss ? ss->impl->GetNumberOfStems() : 0;
}

static const SherpaOnnxSourceSeparationOutput *ProcessOfflineSourceSeparation(
    const SherpaOnnxOfflineSourceSeparation *ss, const float *const *samples,
    int32_t num_channels, int32_t num_samples, int32_t sample_rate,
    sherpa_onnx::OfflineSourceSeparationProgressCallback callback, void *arg) {
  if (ss == nullptr) {
    return nullptr;
  }

  if (samples == nullptr) {
    return nullptr;
  }

  if (num_samples <= 0) {
    return nullptr;
  }

  sherpa_onnx::OfflineSourceSeparationInput input;
  input.sample_rate = sample_rate;
  input.samples.data.resize(num_channels);
  for (int32_t i = 0; i < num_channels; ++i) {
    input.samples.data[i].assign(samples[i], samples[i] + num_samples);
  }

  auto output = ss->impl->Process(input, std::move(callback), arg);

  auto *ans = new SherpaOnnxSourceSeparationOutput;
  ans->sample_rate = output.sample_rate;
  ans->num_stems = static_cast<int32_t>(output.stems.size());

  auto *stems = new SherpaOnnxSourceSeparationStem[ans->num_stems];
  for (int32_t s = 0; s < ans->num_stems; ++s) {
    auto &stem = output.stems[s];
    int32_t nc = static_cast<int32_t>(stem.data.size());
    stems[s].num_channels = nc;
    stems[s].n = nc > 0 ? static_cast<int32_t>(stem.data[0].size()) : 0;

    auto **channel_data = new float *[nc];
    for (int32_t c = 0; c < nc; ++c) {
      channel_data[c] = new float[stem.data[c].size()];
      std::copy(stem.data[c].begin(), stem.data[c].end(), channel_data[c]);
    }
    stems[s].samples = channel_data;
  }
  ans->stems = stems;

  return ans;
}

const SherpaOnnxSourceSeparationOutput *
SherpaOnnxOfflineSourceSeparationProcess(
    const SherpaOnnxOfflineSourceSeparation *ss, const float *const *samples,
    int32_t num_channels, int32_t num_samples, int32_t sample_rate) {
  return ProcessOfflineSourceSeparation(ss, samples, num_channels, num_samples,
                                        sample_rate, nullptr, nullptr);
}

const SherpaOnnxSourceSeparationOutput *
SherpaOnnxOfflineSourceSeparationProcessWithCallback(
    const SherpaOnnxOfflineSourceSeparation *ss, const float *const *samples,
    int32_t num_channels, int32_t num_samples, int32_t sample_rate,
    SherpaOnnxOfflineSourceSeparationProgressCallback callback, void *arg) {
  return ProcessOfflineSourceSeparation(ss, samples, num_channels, num_samples,
                                        sample_rate, callback, arg);
}

const SherpaOnnxSourceSeparationOutput *
SherpaOnnxOfflineSourceSeparationProcessWithCallbackNoArg(
    const SherpaOnnxOfflineSourceSeparation *ss, const float *const *samples,
    int32_t num_channels, int32_t num_samples, int32_t sample_rate,
    SherpaOnnxOfflineSourceSeparationProgressCallbackNoArg callback) {
  if (callback == nullptr) {
    return ProcessOfflineSourceSeparation(
        ss, samples, num_channels, num_samples, sample_rate, nullptr, nullptr);
  }

  auto wrapper = [callback](int32_t num_processed_chunks,
                            int32_t num_total_chunks, void *) {
    return callback(num_processed_chunks, num_total_chunks);
  };

  return ProcessOfflineSourceSeparation(ss, samples, num_channels, num_samples,
                                        sample_rate, wrapper, nullptr);
}

void SherpaOnnxDestroySourceSeparationOutput(
    const SherpaOnnxSourceSeparationOutput *p) {
  if (!p) return;
  for (int32_t s = 0; s < p->num_stems; ++s) {
    for (int32_t c = 0; c < p->stems[s].num_channels; ++c) {
      delete[] p->stems[s].samples[c];
    }
    delete[] p->stems[s].samples;
  }
  delete[] p->stems;
  delete p;
}

struct SherpaOnnxOnlineSpeechDenoiser {
  std::unique_ptr<sherpa_onnx::OnlineSpeechDenoiser> impl;
};

static sherpa_onnx::OnlineSpeechDenoiserConfig GetOnlineSpeechDenoiserConfig(
    const SherpaOnnxOnlineSpeechDenoiserConfig *config) {
  sherpa_onnx::OnlineSpeechDenoiserConfig c;
  c.model.gtcrn.model = SHERPA_ONNX_OR(config->model.gtcrn.model, "");
  c.model.num_threads = GetNumThreads(config->model.num_threads);
  c.model.debug = config->model.debug;
  c.model.provider = SHERPA_ONNX_OR(config->model.provider, "cpu");
  c.model.dpdfnet.model = SHERPA_ONNX_OR(config->model.dpdfnet.model, "");
  c.model.voxlock.enroll_model =
      SHERPA_ONNX_OR(config->model.voxlock.enroll_model, "");
  c.model.voxlock.chunk_model =
      SHERPA_ONNX_OR(config->model.voxlock.chunk_model, "");
  c.model.voxlock.voice_sample =
      SHERPA_ONNX_OR(config->model.voxlock.voice_sample, "");

  if (c.model.debug) {
#if __OHOS__
    SHERPA_ONNX_LOGE("%{public}s\n", c.ToString().c_str());
#else
    SHERPA_ONNX_LOGE("%s\n", c.ToString().c_str());
#endif
  }

  return c;
}

const SherpaOnnxOnlineSpeechDenoiser *SherpaOnnxCreateOnlineSpeechDenoiser(
    const SherpaOnnxOnlineSpeechDenoiserConfig *config) {
  if (config == nullptr) {
    return nullptr;
  }

  auto sd_config = GetOnlineSpeechDenoiserConfig(config);

  if (!sd_config.Validate()) {
    SHERPA_ONNX_LOGE("Errors in config");
    return nullptr;
  }

  auto *sd = new SherpaOnnxOnlineSpeechDenoiser;
  try {
    sd->impl = std::make_unique<sherpa_onnx::OnlineSpeechDenoiser>(sd_config);
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to create OnlineSpeechDenoiser: %s", e.what());
    delete sd;
    return nullptr;
  }
  return sd;
}

void SherpaOnnxDestroyOnlineSpeechDenoiser(
    const SherpaOnnxOnlineSpeechDenoiser *sd) {
  if (!sd) return;
  delete sd;
}

int32_t SherpaOnnxOnlineSpeechDenoiserGetSampleRate(
    const SherpaOnnxOnlineSpeechDenoiser *sd) {
  if (sd == nullptr) {
    return 0;
  }

  return sd->impl->GetSampleRate();
}

int32_t SherpaOnnxOnlineSpeechDenoiserGetFrameShiftInSamples(
    const SherpaOnnxOnlineSpeechDenoiser *sd) {
  if (sd == nullptr) {
    return 0;
  }

  return sd->impl->GetFrameShiftInSamples();
}

const SherpaOnnxDenoisedAudio *SherpaOnnxOnlineSpeechDenoiserRun(
    const SherpaOnnxOnlineSpeechDenoiser *sd, const float *samples, int32_t n,
    int32_t sample_rate) {
  if (sd == nullptr) {
    return nullptr;
  }

  if (samples == nullptr && n > 0) {
    return nullptr;
  }

  auto audio = sd->impl->Run(samples, n, sample_rate);

  if (audio.samples.empty()) {
    return nullptr;
  }

  return CreateDenoisedAudio(audio);
}

const SherpaOnnxDenoisedAudio *SherpaOnnxOnlineSpeechDenoiserFlush(
    const SherpaOnnxOnlineSpeechDenoiser *sd) {
  if (sd == nullptr) {
    return nullptr;
  }

  auto audio = sd->impl->Flush();

  if (audio.samples.empty()) {
    return nullptr;
  }

  return CreateDenoisedAudio(audio);
}

void SherpaOnnxOnlineSpeechDenoiserReset(
    const SherpaOnnxOnlineSpeechDenoiser *sd) {
  if (sd == nullptr) {
    return;
  }

  sd->impl->Reset();
}

int32_t SherpaOnnxOnlineSpeechDenoiserSetVoiceSample(
    const SherpaOnnxOnlineSpeechDenoiser *sd, const float *samples, int32_t n,
    int32_t sample_rate) {
  if (sd == nullptr || sd->impl == nullptr) {
    return -1;
  }
  if (samples == nullptr && n > 0) {
    return -1;
  }

  try {
    return sd->impl->SetVoiceSample(samples, n, sample_rate) ? 0 : -1;
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to set voice sample: %s", e.what());
    return -1;
  }
}

#if SHERPA_ONNX_ENABLE_SPEAKER_DIARIZATION

struct SherpaOnnxOnlineSpeakerDiarization {
  sherpa_onnx::OnlineSpeakerDiarization impl;
};

const SherpaOnnxOnlineSpeakerDiarization *
SherpaOnnxCreateOnlineSpeakerDiarization(
    const SherpaOnnxOnlineSpeakerDiarizationConfig *config) try {
  if (!config || !config->model) {
    return nullptr;
  }
  sherpa_onnx::OnlineSpeakerDiarizationConfig settings;
  settings.model = config->model;
  settings.chunk_size_ms = config->chunk_size_ms;
  settings.num_threads = SHERPA_ONNX_OR(config->num_threads, 1);
  settings.debug = config->debug;
  settings.provider = SHERPA_ONNX_OR(config->provider, "cpu");
  if (!settings.Validate()) {
    return nullptr;
  }
  return new SherpaOnnxOnlineSpeakerDiarization{
      sherpa_onnx::OnlineSpeakerDiarization(settings)};
} catch (const std::exception &error) {
  SHERPA_ONNX_LOGE("%s", error.what());
  return nullptr;
}

void SherpaOnnxDestroyOnlineSpeakerDiarization(
    const SherpaOnnxOnlineSpeakerDiarization *sd) {
  delete sd;
}

int32_t SherpaOnnxOnlineSpeakerDiarizationGetSampleRate(
    const SherpaOnnxOnlineSpeakerDiarization *sd) {
  return sd ? sd->impl.SampleRate() : 0;
}

const SherpaOnnxOnlineStream *SherpaOnnxOnlineSpeakerDiarizationCreateStream(
    const SherpaOnnxOnlineSpeakerDiarization *sd) try {
  if (!sd) {
    return nullptr;
  }
  return new SherpaOnnxOnlineStream{sd->impl.CreateStream()};
} catch (const std::exception &error) {
  SHERPA_ONNX_LOGE("%s", error.what());
  return nullptr;
}

int32_t SherpaOnnxOnlineSpeakerDiarizationIsReady(
    const SherpaOnnxOnlineSpeakerDiarization *sd,
    const SherpaOnnxOnlineStream *stream) try {
  if (!sd || !stream) {
    return -1;
  }
  return sd->impl.IsReady(stream->impl.get());
} catch (const std::exception &error) {
  SHERPA_ONNX_LOGE("%s", error.what());
  return -1;
}

int32_t SherpaOnnxOnlineSpeakerDiarizationDecodeStream(
    const SherpaOnnxOnlineSpeakerDiarization *sd,
    const SherpaOnnxOnlineStream *stream) try {
  if (!sd || !stream) {
    return 0;
  }
  sd->impl.DecodeStream(stream->impl.get());
  return 1;
} catch (const std::exception &error) {
  SHERPA_ONNX_LOGE("%s", error.what());
  return 0;
}

int32_t SherpaOnnxOnlineSpeakerDiarizationReset(
    const SherpaOnnxOnlineSpeakerDiarization *sd,
    const SherpaOnnxOnlineStream *stream) try {
  if (!sd || !stream) {
    return 0;
  }
  sd->impl.Reset(stream->impl.get());
  return 1;
} catch (const std::exception &error) {
  SHERPA_ONNX_LOGE("%s", error.what());
  return 0;
}

int32_t SherpaOnnxOnlineSpeakerDiarizationGetResult(
    const SherpaOnnxOnlineSpeakerDiarization *sd,
    const SherpaOnnxOnlineStream *stream,
    SherpaOnnxOnlineSpeakerDiarizationResult *result) try {
  if (!result) {
    return 0;
  }
  *result = {};
  if (!sd || !stream) {
    return 0;
  }
  const auto &block = sd->impl.GetResultView(stream->impl.get());
  result->start_frame = block.start_frame;
  result->frame_shift = block.frame_shift;
  result->num_speaker_slots = block.num_speaker_slots;
  if (!block.speaker_activity.empty()) {
    result->speaker_activity = block.speaker_activity.data();
  }
  result->num_frames = block.NumFrames();
  return 1;
} catch (const std::exception &error) {
  SHERPA_ONNX_LOGE("%s", error.what());
  return 0;
}

struct SherpaOnnxOfflineSpeakerDiarization {
  std::unique_ptr<sherpa_onnx::OfflineSpeakerDiarization> impl;
};

struct SherpaOnnxOfflineSpeakerDiarizationResult {
  sherpa_onnx::OfflineSpeakerDiarizationResult impl;
};

static sherpa_onnx::OfflineSpeakerDiarizationConfig
GetOfflineSpeakerDiarizationConfig(
    const SherpaOnnxOfflineSpeakerDiarizationConfig *config) {
  sherpa_onnx::OfflineSpeakerDiarizationConfig sd_config;

  sd_config.segmentation.pyannote.model =
      SHERPA_ONNX_OR(config->segmentation.pyannote.model, "");
  sd_config.segmentation.pyannote.window_shift_ratio =
      config->segmentation.pyannote.window_shift_ratio <= 0
          ? 0.1f
          : config->segmentation.pyannote.window_shift_ratio;
  sd_config.segmentation.num_threads =
      GetNumThreads(config->segmentation.num_threads);
  sd_config.segmentation.debug = config->segmentation.debug;
  sd_config.segmentation.provider =
      SHERPA_ONNX_OR(config->segmentation.provider, "cpu");
  if (sd_config.segmentation.provider.empty()) {
    sd_config.segmentation.provider = "cpu";
  }

  sd_config.embedding.model = SHERPA_ONNX_OR(config->embedding.model, "");
  sd_config.embedding.num_threads =
      GetNumThreads(config->embedding.num_threads);
  sd_config.embedding.debug = config->embedding.debug;
  sd_config.embedding.provider =
      SHERPA_ONNX_OR(config->embedding.provider, "cpu");
  if (sd_config.embedding.provider.empty()) {
    sd_config.embedding.provider = "cpu";
  }

  sd_config.clustering.num_clusters =
      SHERPA_ONNX_OR(config->clustering.num_clusters, -1);

  sd_config.clustering.threshold =
      SHERPA_ONNX_OR(config->clustering.threshold, 0.5);

  sd_config.clustering.compute_confidence =
      config->clustering.compute_confidence != 0;

  sd_config.min_duration_on = SHERPA_ONNX_OR(config->min_duration_on, 0.3);

  sd_config.min_duration_off = SHERPA_ONNX_OR(config->min_duration_off, 0.5);

  if (sd_config.segmentation.debug || sd_config.embedding.debug) {
#if __OHOS__
    SHERPA_ONNX_LOGE("%{public}s\n", sd_config.ToString().c_str());
#else
    SHERPA_ONNX_LOGE("%s\n", sd_config.ToString().c_str());
#endif
  }

  return sd_config;
}

const SherpaOnnxOfflineSpeakerDiarization *
SherpaOnnxCreateOfflineSpeakerDiarization(
    const SherpaOnnxOfflineSpeakerDiarizationConfig *config) {
  auto sd_config = GetOfflineSpeakerDiarizationConfig(config);

  if (!sd_config.Validate()) {
    SHERPA_ONNX_LOGE("Errors in config");
    return nullptr;
  }

  SherpaOnnxOfflineSpeakerDiarization *sd =
      new SherpaOnnxOfflineSpeakerDiarization;

  try {
    sd->impl =
        std::make_unique<sherpa_onnx::OfflineSpeakerDiarization>(sd_config);
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to create OfflineSpeakerDiarization: %s",
                     e.what());
    delete sd;
    return nullptr;
  }

  return sd;
}

void SherpaOnnxDestroyOfflineSpeakerDiarization(
    const SherpaOnnxOfflineSpeakerDiarization *sd) {
  if (!sd) return;
  delete sd;
}

int32_t SherpaOnnxOfflineSpeakerDiarizationGetSampleRate(
    const SherpaOnnxOfflineSpeakerDiarization *sd) {
  return sd->impl->SampleRate();
}

void SherpaOnnxOfflineSpeakerDiarizationSetConfig(
    const SherpaOnnxOfflineSpeakerDiarization *sd,
    const SherpaOnnxOfflineSpeakerDiarizationConfig *config) {
  sherpa_onnx::OfflineSpeakerDiarizationConfig sd_config;

  sd_config.clustering.num_clusters =
      SHERPA_ONNX_OR(config->clustering.num_clusters, -1);

  sd_config.clustering.threshold =
      SHERPA_ONNX_OR(config->clustering.threshold, 0.5);

  sd_config.clustering.compute_confidence =
      config->clustering.compute_confidence != 0;

  sd->impl->SetConfig(sd_config);
}

int32_t SherpaOnnxOfflineSpeakerDiarizationResultGetNumSpeakers(
    const SherpaOnnxOfflineSpeakerDiarizationResult *r) {
  return r->impl.NumSpeakers();
}

int32_t SherpaOnnxOfflineSpeakerDiarizationResultGetNumSegments(
    const SherpaOnnxOfflineSpeakerDiarizationResult *r) {
  return r->impl.NumSegments();
}

const SherpaOnnxOfflineSpeakerDiarizationSegment *
SherpaOnnxOfflineSpeakerDiarizationResultSortByStartTime(
    const SherpaOnnxOfflineSpeakerDiarizationResult *r) {
  if (r->impl.NumSegments() == 0) {
    return nullptr;
  }

  auto segments = r->impl.SortByStartTime();

  int32_t n = segments.size();
  SherpaOnnxOfflineSpeakerDiarizationSegment *ans =
      new SherpaOnnxOfflineSpeakerDiarizationSegment[n];

  for (int32_t i = 0; i != n; ++i) {
    const auto &s = segments[i];

    ans[i].start = s.Start();
    ans[i].end = s.End();
    ans[i].speaker = s.Speaker();
    ans[i].confidence = s.Confidence();
  }

  return ans;
}

void SherpaOnnxOfflineSpeakerDiarizationDestroySegment(
    const SherpaOnnxOfflineSpeakerDiarizationSegment *s) {
  if (!s) return;
  delete[] s;
}

const SherpaOnnxOfflineSpeakerDiarizationResult *
SherpaOnnxOfflineSpeakerDiarizationProcess(
    const SherpaOnnxOfflineSpeakerDiarization *sd, const float *samples,
    int32_t n) {
  auto ans = new SherpaOnnxOfflineSpeakerDiarizationResult;
  ans->impl = sd->impl->Process(samples, n);

  return ans;
}

void SherpaOnnxOfflineSpeakerDiarizationDestroyResult(
    const SherpaOnnxOfflineSpeakerDiarizationResult *r) {
  if (!r) return;
  delete r;
}

const SherpaOnnxOfflineSpeakerDiarizationResult *
SherpaOnnxOfflineSpeakerDiarizationProcessWithCallback(
    const SherpaOnnxOfflineSpeakerDiarization *sd, const float *samples,
    int32_t n, SherpaOnnxOfflineSpeakerDiarizationProgressCallback callback,
    void *arg) {
  auto ans = new SherpaOnnxOfflineSpeakerDiarizationResult;
  ans->impl = sd->impl->Process(samples, n, callback, arg);

  return ans;
}

const SherpaOnnxOfflineSpeakerDiarizationResult *
SherpaOnnxOfflineSpeakerDiarizationProcessWithCallbackNoArg(
    const SherpaOnnxOfflineSpeakerDiarization *sd, const float *samples,
    int32_t n,
    SherpaOnnxOfflineSpeakerDiarizationProgressCallbackNoArg callback) {
  auto wrapper = [callback](int32_t num_processed_chunks,
                            int32_t num_total_chunks, void *) {
    return callback(num_processed_chunks, num_total_chunks);
  };

  auto ans = new SherpaOnnxOfflineSpeakerDiarizationResult;
  ans->impl = sd->impl->Process(samples, n, wrapper);

  return ans;
}

const SherpaOnnxOfflineStream *
SherpaOnnxOfflineSpeakerDiarizationCreateOfflineStream(
    const SherpaOnnxOfflineSpeakerDiarization *sd) {
  if (!sd) return nullptr;
  return new SherpaOnnxOfflineStream(sd->impl->CreateStream());
}

const SherpaOnnxOfflineSpeakerDiarizationResult *
SherpaOnnxOfflineSpeakerDiarizationProcessStream(
    const SherpaOnnxOfflineSpeakerDiarization *sd,
    const SherpaOnnxOfflineStream *stream) {
  return SherpaOnnxOfflineSpeakerDiarizationProcessStreamWithCallback(
      sd, stream, nullptr, nullptr);
}

const SherpaOnnxOfflineSpeakerDiarizationResult *
SherpaOnnxOfflineSpeakerDiarizationProcessStreamWithCallback(
    const SherpaOnnxOfflineSpeakerDiarization *sd,
    const SherpaOnnxOfflineStream *stream,
    SherpaOnnxOfflineSpeakerDiarizationProgressCallback callback, void *arg) {
  if (!sd || !stream) return nullptr;
  return new SherpaOnnxOfflineSpeakerDiarizationResult{
      sd->impl->Process(stream->impl.get(), callback, arg)};
}

const SherpaOnnxOfflineSpeakerDiarizationResult *
SherpaOnnxOfflineSpeakerDiarizationProcessStreamWithCallbackNoArg(
    const SherpaOnnxOfflineSpeakerDiarization *sd,
    const SherpaOnnxOfflineStream *stream,
    SherpaOnnxOfflineSpeakerDiarizationProgressCallbackNoArg callback) {
  if (!callback) {
    return SherpaOnnxOfflineSpeakerDiarizationProcessStream(sd, stream);
  }
  if (!sd || !stream) return nullptr;

  auto wrapper = [callback](int32_t num_processed_chunks,
                            int32_t num_total_chunks, void *) {
    return callback(num_processed_chunks, num_total_chunks);
  };
  return new SherpaOnnxOfflineSpeakerDiarizationResult{
      sd->impl->Process(stream->impl.get(), wrapper)};
}
#else

const SherpaOnnxOnlineSpeakerDiarization *
SherpaOnnxCreateOnlineSpeakerDiarization(
    const SherpaOnnxOnlineSpeakerDiarizationConfig *config) {
  return nullptr;
}

void SherpaOnnxDestroyOnlineSpeakerDiarization(
    const SherpaOnnxOnlineSpeakerDiarization *sd) {}

int32_t SherpaOnnxOnlineSpeakerDiarizationGetSampleRate(
    const SherpaOnnxOnlineSpeakerDiarization *sd) {
  return 0;
}

const SherpaOnnxOnlineStream *SherpaOnnxOnlineSpeakerDiarizationCreateStream(
    const SherpaOnnxOnlineSpeakerDiarization *sd) {
  return nullptr;
}

int32_t SherpaOnnxOnlineSpeakerDiarizationIsReady(
    const SherpaOnnxOnlineSpeakerDiarization *sd,
    const SherpaOnnxOnlineStream *stream) {
  return -1;
}

int32_t SherpaOnnxOnlineSpeakerDiarizationDecodeStream(
    const SherpaOnnxOnlineSpeakerDiarization *sd,
    const SherpaOnnxOnlineStream *stream) {
  return 0;
}

int32_t SherpaOnnxOnlineSpeakerDiarizationReset(
    const SherpaOnnxOnlineSpeakerDiarization *sd,
    const SherpaOnnxOnlineStream *stream) {
  return 0;
}

int32_t SherpaOnnxOnlineSpeakerDiarizationGetResult(
    const SherpaOnnxOnlineSpeakerDiarization *sd,
    const SherpaOnnxOnlineStream *stream,
    SherpaOnnxOnlineSpeakerDiarizationResult *result) {
  if (result) {
    *result = {};
  }
  return 0;
}

const SherpaOnnxOfflineSpeakerDiarization *
SherpaOnnxCreateOfflineSpeakerDiarization(
    const SherpaOnnxOfflineSpeakerDiarizationConfig *config) {
  SHERPA_ONNX_LOGE(
      "Speaker diarization is not enabled. Please rebuild sherpa-onnx");
  return nullptr;
}

void SherpaOnnxDestroyOfflineSpeakerDiarization(
    const SherpaOnnxOfflineSpeakerDiarization *sd) {
  SHERPA_ONNX_LOGE(
      "Speaker diarization is not enabled. Please rebuild sherpa-onnx");
}

int32_t SherpaOnnxOfflineSpeakerDiarizationGetSampleRate(
    const SherpaOnnxOfflineSpeakerDiarization *sd) {
  SHERPA_ONNX_LOGE(
      "Speaker diarization is not enabled. Please rebuild sherpa-onnx");
  return 0;
}

void SherpaOnnxOfflineSpeakerDiarizationSetConfig(
    const SherpaOnnxOfflineSpeakerDiarization *sd,
    const SherpaOnnxOfflineSpeakerDiarizationConfig *config) {
  SHERPA_ONNX_LOGE(
      "Speaker diarization is not enabled. Please rebuild sherpa-onnx");
}

int32_t SherpaOnnxOfflineSpeakerDiarizationResultGetNumSpeakers(
    const SherpaOnnxOfflineSpeakerDiarizationResult *r) {
  SHERPA_ONNX_LOGE(
      "Speaker diarization is not enabled. Please rebuild sherpa-onnx");
  return 0;
}

int32_t SherpaOnnxOfflineSpeakerDiarizationResultGetNumSegments(
    const SherpaOnnxOfflineSpeakerDiarizationResult *r) {
  SHERPA_ONNX_LOGE(
      "Speaker diarization is not enabled. Please rebuild sherpa-onnx");
  return 0;
}

const SherpaOnnxOfflineSpeakerDiarizationSegment *
SherpaOnnxOfflineSpeakerDiarizationResultSortByStartTime(
    const SherpaOnnxOfflineSpeakerDiarizationResult *r) {
  SHERPA_ONNX_LOGE(
      "Speaker diarization is not enabled. Please rebuild sherpa-onnx");
  return nullptr;
}

void SherpaOnnxOfflineSpeakerDiarizationDestroySegment(
    const SherpaOnnxOfflineSpeakerDiarizationSegment *s) {
  SHERPA_ONNX_LOGE(
      "Speaker diarization is not enabled. Please rebuild sherpa-onnx");
}

const SherpaOnnxOfflineSpeakerDiarizationResult *
SherpaOnnxOfflineSpeakerDiarizationProcess(
    const SherpaOnnxOfflineSpeakerDiarization *sd, const float *samples,
    int32_t n) {
  SHERPA_ONNX_LOGE(
      "Speaker diarization is not enabled. Please rebuild sherpa-onnx");
  return nullptr;
}

const SherpaOnnxOfflineSpeakerDiarizationResult *
SherpaOnnxOfflineSpeakerDiarizationProcessWithCallback(
    const SherpaOnnxOfflineSpeakerDiarization *sd, const float *samples,
    int32_t n, SherpaOnnxOfflineSpeakerDiarizationProgressCallback callback,
    void *arg) {
  SHERPA_ONNX_LOGE(
      "Speaker diarization is not enabled. Please rebuild sherpa-onnx");
  return nullptr;
}

const SherpaOnnxOfflineSpeakerDiarizationResult *
SherpaOnnxOfflineSpeakerDiarizationProcessWithCallbackNoArg(
    const SherpaOnnxOfflineSpeakerDiarization *sd, const float *samples,
    int32_t n,
    SherpaOnnxOfflineSpeakerDiarizationProgressCallbackNoArg callback) {
  SHERPA_ONNX_LOGE(
      "Speaker diarization is not enabled. Please rebuild sherpa-onnx");
  return nullptr;
}

const SherpaOnnxOfflineStream *
SherpaOnnxOfflineSpeakerDiarizationCreateOfflineStream(
    const SherpaOnnxOfflineSpeakerDiarization *sd) {
  SHERPA_ONNX_LOGE(
      "Speaker diarization is not enabled. Please rebuild sherpa-onnx");
  return nullptr;
}

const SherpaOnnxOfflineSpeakerDiarizationResult *
SherpaOnnxOfflineSpeakerDiarizationProcessStream(
    const SherpaOnnxOfflineSpeakerDiarization *sd,
    const SherpaOnnxOfflineStream *stream) {
  SHERPA_ONNX_LOGE(
      "Speaker diarization is not enabled. Please rebuild sherpa-onnx");
  return nullptr;
}

const SherpaOnnxOfflineSpeakerDiarizationResult *
SherpaOnnxOfflineSpeakerDiarizationProcessStreamWithCallback(
    const SherpaOnnxOfflineSpeakerDiarization *sd,
    const SherpaOnnxOfflineStream *stream,
    SherpaOnnxOfflineSpeakerDiarizationProgressCallback callback, void *arg) {
  SHERPA_ONNX_LOGE(
      "Speaker diarization is not enabled. Please rebuild sherpa-onnx");
  return nullptr;
}

const SherpaOnnxOfflineSpeakerDiarizationResult *
SherpaOnnxOfflineSpeakerDiarizationProcessStreamWithCallbackNoArg(
    const SherpaOnnxOfflineSpeakerDiarization *sd,
    const SherpaOnnxOfflineStream *stream,
    SherpaOnnxOfflineSpeakerDiarizationProgressCallbackNoArg callback) {
  SHERPA_ONNX_LOGE(
      "Speaker diarization is not enabled. Please rebuild sherpa-onnx");
  return nullptr;
}

void SherpaOnnxOfflineSpeakerDiarizationDestroyResult(
    const SherpaOnnxOfflineSpeakerDiarizationResult *r) {
  SHERPA_ONNX_LOGE(
      "Speaker diarization is not enabled. Please rebuild sherpa-onnx");
}

#endif

#ifdef __OHOS__

const SherpaOnnxOfflineSpeechDenoiser *
SherpaOnnxCreateOfflineSpeechDenoiserOHOS(
    const SherpaOnnxOfflineSpeechDenoiserConfig *config,
    NativeResourceManager *mgr) {
  if (config == nullptr) {
    return nullptr;
  }

  if (!mgr) {
    return SherpaOnnxCreateOfflineSpeechDenoiser(config);
  }

  auto sd_config = GetOfflineSpeechDenoiserConfig(config);

  if (!sd_config.Validate(mgr)) {
    SHERPA_ONNX_LOGE("Errors in config");
    return nullptr;
  }

  SherpaOnnxOfflineSpeechDenoiser *sd = new SherpaOnnxOfflineSpeechDenoiser;

  try {
    sd->impl =
        std::make_unique<sherpa_onnx::OfflineSpeechDenoiser>(mgr, sd_config);
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to create OfflineSpeechDenoiser: %{public}s",
                     e.what());
    delete sd;
    return nullptr;
  }

  return sd;
}

const SherpaOnnxOnlineSpeechDenoiser *SherpaOnnxCreateOnlineSpeechDenoiserOHOS(
    const SherpaOnnxOnlineSpeechDenoiserConfig *config,
    NativeResourceManager *mgr) {
  if (config == nullptr) {
    return nullptr;
  }

  if (mgr == nullptr) {
    return SherpaOnnxCreateOnlineSpeechDenoiser(config);
  }

  auto sd_config = GetOnlineSpeechDenoiserConfig(config);

  if (!sd_config.Validate(mgr)) {
    SHERPA_ONNX_LOGE("Errors in config");
    return nullptr;
  }

  auto *sd = new SherpaOnnxOnlineSpeechDenoiser;
  try {
    sd->impl =
        std::make_unique<sherpa_onnx::OnlineSpeechDenoiser>(mgr, sd_config);
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to create OnlineSpeechDenoiser: %{public}s",
                     e.what());
    delete sd;
    return nullptr;
  }

  return sd;
}

const SherpaOnnxOnlineRecognizer *SherpaOnnxCreateOnlineRecognizerOHOS(
    const SherpaOnnxOnlineRecognizerConfig *config,
    NativeResourceManager *mgr) {
  if (!mgr) {
    return SherpaOnnxCreateOnlineRecognizer(config);
  }

  sherpa_onnx::OnlineRecognizerConfig recognizer_config =
      GetOnlineRecognizerConfig(config);

  if (!recognizer_config.Validate(mgr)) {
    SHERPA_ONNX_LOGE("Errors in config!");
    return nullptr;
  }

  SherpaOnnxOnlineRecognizer *recognizer = new SherpaOnnxOnlineRecognizer;

  try {
    recognizer->impl =
        std::make_unique<sherpa_onnx::OnlineRecognizer>(mgr, recognizer_config);
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to create OnlineRecognizer: %{public}s", e.what());
    delete recognizer;
    return nullptr;
  }

  return recognizer;
}

const SherpaOnnxOnlinePunctuation *SherpaOnnxCreateOnlinePunctuationOHOS(
    const SherpaOnnxOnlinePunctuationConfig *config,
    NativeResourceManager *mgr) {
  if (config == nullptr) {
    return nullptr;
  }

  if (mgr == nullptr) {
    return SherpaOnnxCreateOnlinePunctuation(config);
  }

  auto punctuation_config = GetOnlinePunctuationConfig(config);

  if (!punctuation_config.Validate(mgr)) {
    SHERPA_ONNX_LOGE("Errors in config");
    return nullptr;
  }

  auto *p = new SherpaOnnxOnlinePunctuation;
  try {
    p->impl = std::make_unique<sherpa_onnx::OnlinePunctuation>(
        mgr, punctuation_config);
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to create OnlinePunctuation: %{public}s",
                     e.what());
    delete p;
    return nullptr;
  }
  return p;
}

const SherpaOnnxOfflineRecognizer *SherpaOnnxCreateOfflineRecognizerOHOS(
    const SherpaOnnxOfflineRecognizerConfig *config,
    NativeResourceManager *mgr) {
  if (mgr == nullptr) {
    return SherpaOnnxCreateOfflineRecognizer(config);
  }

  sherpa_onnx::OfflineRecognizerConfig recognizer_config =
      GetOfflineRecognizerConfig(config);

  if (!recognizer_config.Validate(mgr)) {
    SHERPA_ONNX_LOGE("Errors in config");
    return nullptr;
  }

  SherpaOnnxOfflineRecognizer *recognizer = new SherpaOnnxOfflineRecognizer;

  try {
    recognizer->impl = std::make_unique<sherpa_onnx::OfflineRecognizer>(
        mgr, recognizer_config);
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to create OfflineRecognizer: %{public}s",
                     e.what());
    delete recognizer;
    return nullptr;
  }

  return recognizer;
}

const SherpaOnnxVoiceActivityDetector *
SherpaOnnxCreateVoiceActivityDetectorOHOS(
    const SherpaOnnxVadModelConfig *config, float buffer_size_in_seconds,
    NativeResourceManager *mgr) {
  if (mgr == nullptr) {
    return SherpaOnnxCreateVoiceActivityDetector(config,
                                                 buffer_size_in_seconds);
  }

  if (!config) {
    SHERPA_ONNX_LOGE("vad config is nullptr");
    return nullptr;
  }

  auto vad_config = GetVadModelConfig(config);

  if (!vad_config.Validate(mgr)) {
    SHERPA_ONNX_LOGE("Errors in config");
    return nullptr;
  }

  SherpaOnnxVoiceActivityDetector *p = new SherpaOnnxVoiceActivityDetector;
  try {
    p->impl = std::make_unique<sherpa_onnx::VoiceActivityDetector>(
        mgr, vad_config, buffer_size_in_seconds);
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to create VoiceActivityDetector: %{public}s",
                     e.what());
    delete p;
    return nullptr;
  }

  return p;
}

const SherpaOnnxSpeakerEmbeddingExtractor *
SherpaOnnxCreateSpeakerEmbeddingExtractorOHOS(
    const SherpaOnnxSpeakerEmbeddingExtractorConfig *config,
    NativeResourceManager *mgr) {
  if (!mgr) {
    return SherpaOnnxCreateSpeakerEmbeddingExtractor(config);
  }

  auto c = GetSpeakerEmbeddingExtractorConfig(config);

  if (!c.Validate(mgr)) {
    SHERPA_ONNX_LOGE("Errors in config!");
    return nullptr;
  }

  auto p = new SherpaOnnxSpeakerEmbeddingExtractor;

  try {
    p->impl = std::make_unique<sherpa_onnx::SpeakerEmbeddingExtractor>(mgr, c);
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to create SpeakerEmbeddingExtractor: %{public}s",
                     e.what());
    delete p;
    return nullptr;
  }

  return p;
}

const SherpaOnnxKeywordSpotter *SherpaOnnxCreateKeywordSpotterOHOS(
    const SherpaOnnxKeywordSpotterConfig *config, NativeResourceManager *mgr) {
  if (!mgr) {
    return SherpaOnnxCreateKeywordSpotter(config);
  }

  auto spotter_config = GetKeywordSpotterConfig(config);

  if (!spotter_config.Validate(mgr)) {
    SHERPA_ONNX_LOGE("Errors in config!");
    return nullptr;
  }

  SherpaOnnxKeywordSpotter *spotter = new SherpaOnnxKeywordSpotter;

  try {
    spotter->impl =
        std::make_unique<sherpa_onnx::KeywordSpotter>(mgr, spotter_config);
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to create KeywordSpotter: %{public}s", e.what());
    delete spotter;
    return nullptr;
  }

  return spotter;
}

#if SHERPA_ONNX_ENABLE_TTS == 1
const SherpaOnnxOfflineTts *SherpaOnnxCreateOfflineTtsOHOS(
    const SherpaOnnxOfflineTtsConfig *config, NativeResourceManager *mgr) {
  if (!mgr) {
    return SherpaOnnxCreateOfflineTts(config);
  }

  auto tts_config = GetOfflineTtsConfig(config);

  if (!tts_config.Validate(mgr)) {
    SHERPA_ONNX_LOGE("Errors in config");
    return nullptr;
  }

  SherpaOnnxOfflineTts *tts = new SherpaOnnxOfflineTts;

  try {
    tts->impl = std::make_unique<sherpa_onnx::OfflineTts>(mgr, tts_config);
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to create OfflineTts: %{public}s", e.what());
    delete tts;
    return nullptr;
  }

  return tts;
}
#else
const SherpaOnnxOfflineTts *SherpaOnnxCreateOfflineTtsOHOS(
    const SherpaOnnxOfflineTtsConfig *config, NativeResourceManager *mgr) {
  SHERPA_ONNX_LOGE("TTS is not enabled. Please rebuild sherpa-onnx");
  return nullptr;
}
#endif  // #if SHERPA_ONNX_ENABLE_TTS == 1

const SherpaOnnxOfflinePunctuation *SherpaOnnxCreateOfflinePunctuationOHOS(
    const SherpaOnnxOfflinePunctuationConfig *config,
    NativeResourceManager *mgr) {
  if (config == nullptr) {
    return nullptr;
  }

  if (!mgr) {
    return SherpaOnnxCreateOfflinePunctuation(config);
  }

  auto c = GetOfflinePunctuationConfig(config);
  if (c.model.ct_transformer.empty()) {
    SHERPA_ONNX_LOGE(
        "Please specify a punctuation model! Return a null pointer");
    return nullptr;
  }

  if (!c.Validate(mgr)) {
    SHERPA_ONNX_LOGE("Errors in config");
    return nullptr;
  }

  auto *punct = new SherpaOnnxOfflinePunctuation;
  try {
    punct->impl = std::make_unique<sherpa_onnx::OfflinePunctuation>(mgr, c);
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to create OfflinePunctuation: %{public}s",
                     e.what());
    delete punct;
    return nullptr;
  }

  return punct;
}

#if SHERPA_ONNX_ENABLE_SPEAKER_DIARIZATION
const SherpaOnnxOfflineSpeakerDiarization *
SherpaOnnxCreateOfflineSpeakerDiarizationOHOS(
    const SherpaOnnxOfflineSpeakerDiarizationConfig *config,
    NativeResourceManager *mgr) {
  if (!mgr) {
    return SherpaOnnxCreateOfflineSpeakerDiarization(config);
  }

  auto sd_config = GetOfflineSpeakerDiarizationConfig(config);

  if (!sd_config.Validate(mgr)) {
    SHERPA_ONNX_LOGE("Errors in config");
    return nullptr;
  }

  SherpaOnnxOfflineSpeakerDiarization *sd =
      new SherpaOnnxOfflineSpeakerDiarization;

  try {
    sd->impl = std::make_unique<sherpa_onnx::OfflineSpeakerDiarization>(
        mgr, sd_config);
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to create OfflineSpeakerDiarization: %{public}s",
                     e.what());
    delete sd;
    return nullptr;
  }

  return sd;
}
#else

const SherpaOnnxOfflineSpeakerDiarization *
SherpaOnnxCreateOfflineSpeakerDiarizationOHOS(
    const SherpaOnnxOfflineSpeakerDiarizationConfig *config,
    NativeResourceManager *mgr) {
  SHERPA_ONNX_LOGE(
      "Speaker diarization is not enabled. Please rebuild sherpa-onnx");
  return nullptr;
}

#endif  // #if SHERPA_ONNX_ENABLE_SPEAKER_DIARIZATION

const SherpaOnnxOfflineSourceSeparation *
SherpaOnnxCreateOfflineSourceSeparationOHOS(
    const SherpaOnnxOfflineSourceSeparationConfig *config,
    NativeResourceManager *mgr) {
  if (config == nullptr) {
    return nullptr;
  }

  if (!mgr) {
    return SherpaOnnxCreateOfflineSourceSeparation(config);
  }

  auto ss_config = GetOfflineSourceSeparationConfig(config);

  if (!ss_config.Validate(mgr)) {
    SHERPA_ONNX_LOGE("Errors in source separation config");
    return nullptr;
  }

  auto *ss = new SherpaOnnxOfflineSourceSeparation;
  try {
    ss->impl =
        std::make_unique<sherpa_onnx::OfflineSourceSeparation>(mgr, ss_config);
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to create OfflineSourceSeparation: %{public}s",
                     e.what());
    delete ss;
    return nullptr;
  }

  return ss;
}

#endif  // #ifdef __OHOS__

struct SherpaOnnxOfflineMachineTranslation {
  std::unique_ptr<sherpa_onnx::OfflineMachineTranslation> impl;
};

struct SherpaOnnxOfflineTextStream {
  std::unique_ptr<sherpa_onnx::OfflineTextStream> impl;
};

static sherpa_onnx::OfflineMachineTranslationConfig
GetOfflineMachineTranslationConfig(
    const SherpaOnnxOfflineMachineTranslationConfig *config) {
  sherpa_onnx::OfflineMachineTranslationConfig c;

  c.model_config.voxnexus.encoder =
      SHERPA_ONNX_OR(config->model.voxnexus.encoder, "");

  c.model_config.voxnexus.decoder =
      SHERPA_ONNX_OR(config->model.voxnexus.decoder, "");

  c.model_config.voxnexus.tokenizer =
      SHERPA_ONNX_OR(config->model.voxnexus.tokenizer, "");

  c.model_config.num_threads = GetNumThreads(config->model.num_threads);

  c.model_config.provider = SHERPA_ONNX_OR(config->model.provider, "cpu");

  c.model_config.debug = config->model.debug != 0;

  c.source_language = SHERPA_ONNX_OR(config->source_language, "");

  c.target_language = SHERPA_ONNX_OR(config->target_language, "");

  c.max_source_tokens = SHERPA_ONNX_OR(config->max_source_tokens, 64);

  c.max_new_tokens = SHERPA_ONNX_OR(config->max_new_tokens, 128);

  c.split_text = config->split_text >= 0;

  return c;
}

const SherpaOnnxOfflineMachineTranslation *
SherpaOnnxCreateOfflineMachineTranslation(
    const SherpaOnnxOfflineMachineTranslationConfig *config) {
  if (!config) {
    return nullptr;
  }

  auto c = GetOfflineMachineTranslationConfig(config);

  if (!c.Validate()) {
    SHERPA_ONNX_LOGE("Errors in config");
    return nullptr;
  }

  auto *ans = new SherpaOnnxOfflineMachineTranslation;
  try {
    ans->impl = std::make_unique<sherpa_onnx::OfflineMachineTranslation>(c);
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to create OfflineMachineTranslation: %s",
                     e.what());
    delete ans;
    return nullptr;
  }

  return ans;
}

void SherpaOnnxDestroyOfflineMachineTranslation(
    const SherpaOnnxOfflineMachineTranslation *translator) {
  delete translator;
}

SherpaOnnxOfflineTextStream *SherpaOnnxOfflineMachineTranslationCreateStream(
    const SherpaOnnxOfflineMachineTranslation *translator) {
  if (!translator || !translator->impl) {
    return nullptr;
  }

  auto *stream = new SherpaOnnxOfflineTextStream;

  stream->impl = translator->impl->CreateStream();

  return stream;
}

void SherpaOnnxOfflineMachineTranslationDestroyStream(
    const SherpaOnnxOfflineTextStream *stream) {
  delete stream;
}

void SherpaOnnxOfflineTextStreamSetSourceText(
    const SherpaOnnxOfflineTextStream *stream, const char *text) {
  if (!stream || !stream->impl || !text) {
    return;
  }

  stream->impl->SetSourceText(text);
}

void SherpaOnnxOfflineTextStreamSetOption(
    const SherpaOnnxOfflineTextStream *stream, const char *key,
    const char *value) {
  if (!stream || !stream->impl || !key || !value) {
    return;
  }

  stream->impl->SetOption(key, value);
}

int32_t SherpaOnnxOfflineTextStreamHasOption(
    const SherpaOnnxOfflineTextStream *stream, const char *key) {
  if (!stream || !stream->impl || !key) {
    return 0;
  }

  return stream->impl->HasOption(key);
}

const char *SherpaOnnxOfflineTextStreamGetOption(
    const SherpaOnnxOfflineTextStream *stream, const char *key) {
  if (!stream || !stream->impl || !key) {
    return "";
  }

  return stream->impl->GetOption(key).c_str();
}

void SherpaOnnxOfflineMachineTranslationTranslateStream(
    const SherpaOnnxOfflineMachineTranslation *translator,
    const SherpaOnnxOfflineTextStream *stream,
    SherpaOnnxOfflineMachineTranslationCallback callback, void *user_data) {
  if (!translator || !translator->impl || !stream || !stream->impl) {
    return;
  }

  sherpa_onnx::OfflineTranslationCallback cpp_callback;

  if (callback) {
    const std::string source_text = stream->impl->GetSourceText();

    cpp_callback = [callback, user_data, source_text](
                       const sherpa_onnx::OfflineTranslationChunkResult &chunk,
                       float progress, void *) -> int32_t {
      const std::string source_chunk = source_text.substr(
          static_cast<size_t>(chunk.source_begin),
          static_cast<size_t>(chunk.source_end - chunk.source_begin));

      SherpaOnnxOfflineTranslationChunkResult c_chunk;
      c_chunk.source_begin = chunk.source_begin;
      c_chunk.source_end = chunk.source_end;
      c_chunk.source_text = source_chunk.c_str();
      c_chunk.text = chunk.text.c_str();
      c_chunk.token_ids = chunk.token_ids.data();
      c_chunk.num_token_ids = static_cast<int32_t>(chunk.token_ids.size());
      c_chunk.input_tokens = chunk.input_tokens;
      c_chunk.generated_tokens = chunk.generated_tokens;
      c_chunk.finish_reason = chunk.finish_reason.c_str();
      return callback(&c_chunk, progress, user_data);
    };
  }

  try {
    translator->impl->TranslateStream(stream->impl.get(), cpp_callback,
                                      nullptr);
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Machine translation failed: %s", e.what());
  }
}

const char *SherpaOnnxOfflineMachineTranslationGetResultAsJson(
    const SherpaOnnxOfflineTextStream *stream) {
  if (!stream || !stream->impl) {
    return nullptr;
  }

  return CopyString(stream->impl->GetResult().AsJsonString());
}

void SherpaOnnxOfflineMachineTranslationDestroyResult(
    const SherpaOnnxOfflineTranslationResult *result) {
  if (!result) {
    return;
  }

  for (int32_t i = 0; i < result->num_chunks; ++i) {
    delete[] result->chunks[i].source_text;
    delete[] result->chunks[i].text;
    delete[] result->chunks[i].token_ids;
    delete[] result->chunks[i].finish_reason;
  }

  delete[] result->chunks;
  delete[] result->text;
  delete[] result->source_language;
  delete[] result->target_language;
  delete[] result->error;
  delete result;
}

const SherpaOnnxOfflineTranslationResult *
SherpaOnnxOfflineMachineTranslationGetResult(
    const SherpaOnnxOfflineTextStream *stream) {
  if (!stream || !stream->impl) {
    return nullptr;
  }

  auto *ans = new SherpaOnnxOfflineTranslationResult{};
  try {
    const auto &result = stream->impl->GetResult();
    const auto &source_text = stream->impl->GetSourceText();

    ans->text = CopyString(result.text);
    ans->source_language = CopyString(result.source_language);
    ans->target_language = CopyString(result.target_language);
    ans->input_tokens = result.input_tokens;
    ans->generated_tokens = result.generated_tokens;
    ans->complete = result.complete;
    ans->cancelled = result.cancelled;
    ans->error = CopyString(result.error);
    auto *chunks =
        new SherpaOnnxOfflineTranslationChunkResult[result.chunks.size()]{};
    ans->chunks = chunks;
    ans->num_chunks = static_cast<int32_t>(result.chunks.size());
    for (int32_t i = 0; i < ans->num_chunks; ++i) {
      const auto &src = result.chunks[i];
      auto &dst = chunks[i];
      dst.source_begin = src.source_begin;
      dst.source_end = src.source_end;
      const auto begin = static_cast<size_t>(src.source_begin);
      const auto length =
          static_cast<size_t>(src.source_end - src.source_begin);
      dst.source_text =
          begin <= source_text.size() && length <= source_text.size() - begin
              ? CopyString(source_text.substr(begin, length))
              : CopyString("");
      dst.text = CopyString(src.text);
      dst.input_tokens = src.input_tokens;
      dst.generated_tokens = src.generated_tokens;
      dst.finish_reason = CopyString(src.finish_reason);
      dst.num_token_ids = static_cast<int32_t>(src.token_ids.size());
      if (!src.token_ids.empty()) {
        auto *token_ids = new int64_t[src.token_ids.size()];
        std::copy(src.token_ids.begin(), src.token_ids.end(), token_ids);
        dst.token_ids = token_ids;
      }
    }
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to copy machine translation result: %s", e.what());
    SherpaOnnxOfflineMachineTranslationDestroyResult(ans);
    return nullptr;
  } catch (...) {
    SHERPA_ONNX_LOGE("Failed to copy machine translation result");
    SherpaOnnxOfflineMachineTranslationDestroyResult(ans);
    return nullptr;
  }

  return ans;
}

void SherpaOnnxOfflineMachineTranslationFreeText(const char *text) {
  delete[] text;
}

struct SherpaOnnxOfflineDiacritization {
  std::unique_ptr<sherpa_onnx::OfflineDiacritization> impl;
};

static sherpa_onnx::OfflineDiacritizationConfig GetOfflineDiacritizationConfig(
    const SherpaOnnxOfflineDiacritizationConfig *config) {
  sherpa_onnx::OfflineDiacritizationConfig c;
  c.model.catt_encoder = SHERPA_ONNX_OR(config->model.catt_encoder, "");
  c.model.catt_decoder = SHERPA_ONNX_OR(config->model.catt_decoder, "");
  c.model.num_threads = GetNumThreads(config->model.num_threads);
  c.model.debug = config->model.debug;
  c.model.provider = SHERPA_ONNX_OR(config->model.provider, "cpu");
  if (c.model.provider.empty()) {
    c.model.provider = "cpu";
  }

  if (config->model.debug) {
#if __OHOS__
    SHERPA_ONNX_LOGE("%{public}s\n", c.ToString().c_str());
#else
    SHERPA_ONNX_LOGE("%s\n", c.ToString().c_str());
#endif
  }

  return c;
}

const SherpaOnnxOfflineDiacritization *SherpaOnnxCreateOfflineDiacritization(
    const SherpaOnnxOfflineDiacritizationConfig *config) {
  if (config == nullptr) {
    return nullptr;
  }

  auto cfg = GetOfflineDiacritizationConfig(config);

  if (!cfg.Validate()) {
    SHERPA_ONNX_LOGE("Errors in config");
    return nullptr;
  }

  SherpaOnnxOfflineDiacritization *diacrt = new SherpaOnnxOfflineDiacritization;
  try {
    diacrt->impl = std::make_unique<sherpa_onnx::OfflineDiacritization>(cfg);
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to create OfflineDiacritization: %s", e.what());
    delete diacrt;
    return nullptr;
  }

  return diacrt;
}

void SherpaOnnxDestroyOfflineDiacritization(
    const SherpaOnnxOfflineDiacritization *diacrt) {
  if (!diacrt) return;
  delete diacrt;
}

const char *SherpaOfflineDiacritizationAddDiacritics(
    const SherpaOnnxOfflineDiacritization *diacrt, const char *text) {
  if (!diacrt || !text) return nullptr;
  std::string text_with_diacritics = diacrt->impl->AddDiacritics(text);

  return CopyString(text_with_diacritics);
}

void SherpaOfflineDiacritizationFreeText(const char *text) {
  if (!text) return;
  delete[] text;
}

// ============================================================
// For forced alignment
// ============================================================

struct SherpaOnnxForcedAligner {
  std::unique_ptr<sherpa_onnx::ForcedAligner> impl;
};

static sherpa_onnx::ForcedAlignerConfig GetForcedAlignerConfig(
    const SherpaOnnxForcedAlignerConfig *config) {
  sherpa_onnx::ForcedAlignerConfig ans;

  ans.model_dir = SHERPA_ONNX_OR(config->model_dir, "");
  ans.lexicon = SHERPA_ONNX_OR(config->lexicon, "");
  ans.options.beam = SHERPA_ONNX_OR(config->options.beam, 10.0f);
  ans.options.retry_beam = SHERPA_ONNX_OR(config->options.retry_beam, 40.0f);
  ans.options.transition_scale =
      SHERPA_ONNX_OR(config->options.transition_scale, 1.0f);
  ans.options.self_loop_scale =
      SHERPA_ONNX_OR(config->options.self_loop_scale, 0.1f);
  ans.options.acoustic_scale =
      SHERPA_ONNX_OR(config->options.acoustic_scale, 0.1f);
  ans.debug = config->debug;

  return ans;
}

SherpaOnnxForcedAligner *SherpaOnnxCreateForcedAligner(
    const SherpaOnnxForcedAlignerConfig *config) {
  if (!config || !config->model_dir || !config->lexicon) {
    SHERPA_ONNX_LOGE("Please set the model_dir and lexicon fields!");
    return nullptr;
  }

  sherpa_onnx::ForcedAlignerConfig c = GetForcedAlignerConfig(config);
  if (!c.Validate()) {
    SHERPA_ONNX_LOGE("Errors found in config!");
    return nullptr;
  }

  SherpaOnnxForcedAligner *ans = new SherpaOnnxForcedAligner;
  try {
    ans->impl = std::make_unique<sherpa_onnx::ForcedAligner>(c);
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to create ForcedAligner: %s", e.what());
    delete ans;
    return nullptr;
  }

  return ans;
}

void SherpaOnnxDestroyForcedAligner(const SherpaOnnxForcedAligner *aligner) {
  delete aligner;
}

SherpaOnnxOfflineStream *SherpaOnnxForcedAlignerCreateStream(
    const SherpaOnnxForcedAligner *aligner) {
  if (!aligner || !aligner->impl) {
    SHERPA_ONNX_LOGE("aligner is null!");
    return nullptr;
  }

  return new SherpaOnnxOfflineStream(aligner->impl->CreateStream());
}

const SherpaOnnxForcedAlignmentResult *SherpaOnnxForcedAlignerCompute(
    const SherpaOnnxForcedAligner *aligner,
    const SherpaOnnxOfflineStream *stream, const char *text) {
  if (!aligner || !aligner->impl) {
    SHERPA_ONNX_LOGE("aligner is null!");
    return nullptr;
  }
  if (!stream || !stream->impl) {
    SHERPA_ONNX_LOGE("stream is null!");
    return nullptr;
  }
  if (!text) {
    SHERPA_ONNX_LOGE("text is null!");
    return nullptr;
  }

  sherpa_onnx::ForcedAlignmentResult result;
  try {
    result = aligner->impl->Compute(stream->impl.get(), text);
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Forced alignment failed: %s", e.what());
    return nullptr;
  }

  SherpaOnnxForcedAlignmentResult *ans = new SherpaOnnxForcedAlignmentResult;

  ans->duration = result.duration;
  // Keep the textgrid empty when there are no tiers; ToTextGrid() emits a
  // TextGrid header even for an empty result.
  if (result.tiers.empty()) {
    ans->textgrid = CopyString("");
  } else {
    ans->textgrid = CopyString(result.ToTextGrid());
  }

  int32_t n = static_cast<int32_t>(result.tiers.size());
  SherpaOnnxForcedAlignmentTier *tiers = new SherpaOnnxForcedAlignmentTier[n];
  for (int32_t i = 0; i != n; ++i) {
    const sherpa_onnx::AlignmentTier &t = result.tiers[i];
    tiers[i].name = CopyString(t.name);

    int32_t m = static_cast<int32_t>(t.intervals.size());
    SherpaOnnxForcedAlignmentInterval *intervals =
        new SherpaOnnxForcedAlignmentInterval[m];
    for (int32_t k = 0; k != m; ++k) {
      intervals[k].start = t.intervals[k].start;
      intervals[k].end = t.intervals[k].end;
      intervals[k].text = CopyString(t.intervals[k].text);
    }
    tiers[i].intervals = intervals;
    tiers[i].num_intervals = m;
  }
  ans->tiers = tiers;
  ans->num_tiers = n;

  return ans;
}

void SherpaOnnxDestroyForcedAlignmentResult(
    const SherpaOnnxForcedAlignmentResult *result) {
  if (!result) return;

  delete[] result->textgrid;

  for (int32_t i = 0; i != result->num_tiers; ++i) {
    const SherpaOnnxForcedAlignmentTier &t = result->tiers[i];
    delete[] t.name;
    for (int32_t k = 0; k != t.num_intervals; ++k) {
      delete[] t.intervals[k].text;
    }
    delete[] t.intervals;
  }
  delete[] result->tiers;

  delete result;
}

#if __OHOS__
SherpaOnnxForcedAligner *SherpaOnnxCreateForcedAlignerOHOS(
    const SherpaOnnxForcedAlignerConfig *config, NativeResourceManager *mgr) {
  if (mgr == nullptr) {
    return SherpaOnnxCreateForcedAligner(config);
  }

  if (!config || !config->model_dir || !config->lexicon) {
    SHERPA_ONNX_LOGE("Please set the model_dir and lexicon fields!");
    return nullptr;
  }

  sherpa_onnx::ForcedAlignerConfig c = GetForcedAlignerConfig(config);
  if (!c.Validate(mgr)) {
    SHERPA_ONNX_LOGE("Errors found in config!");
    return nullptr;
  }

  SherpaOnnxForcedAligner *ans = new SherpaOnnxForcedAligner;
  try {
    ans->impl = std::make_unique<sherpa_onnx::ForcedAligner>(mgr, c);
  } catch (const std::exception &e) {
    SHERPA_ONNX_LOGE("Failed to create ForcedAligner: %{public}s", e.what());
    delete ans;
    return nullptr;
  }

  return ans;
}
#endif
