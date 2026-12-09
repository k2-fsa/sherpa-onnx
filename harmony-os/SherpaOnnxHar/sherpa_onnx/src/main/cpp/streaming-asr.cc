// scripts/node-addon-api/src/streaming-asr.cc
//
// Copyright (c)  2024  Xiaomi Corporation
#include <algorithm>
#include <exception>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "macros.h"  // NOLINT
#include "napi.h"    // NOLINT
#include "sherpa-onnx/c-api/c-api.h"
#include "typed-array.h"  // NOLINT
/*
{
  'featConfig': {
    'sampleRate': 16000,
    'featureDim': 80,
  }
};
 */
SherpaOnnxFeatureConfig GetFeatureConfig(Napi::Object obj) {
  SherpaOnnxFeatureConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("featConfig") || !obj.Get("featConfig").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("featConfig").As<Napi::Object>();

  SHERPA_ONNX_ASSIGN_ATTR_INT32(sample_rate, sampleRate);
  SHERPA_ONNX_ASSIGN_ATTR_INT32(feature_dim, featureDim);

  return c;
}
/*
{
  'transducer': {
    'encoder': './encoder.onnx',
    'decoder': './decoder.onnx',
    'joiner': './joiner.onnx',
  }
}
 */

static SherpaOnnxOnlineTransducerModelConfig GetOnlineTransducerModelConfig(
    Napi::Object obj) {
  SherpaOnnxOnlineTransducerModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("transducer") || !obj.Get("transducer").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("transducer").As<Napi::Object>();

  SHERPA_ONNX_ASSIGN_ATTR_STR(encoder, encoder);
  SHERPA_ONNX_ASSIGN_ATTR_STR(decoder, decoder);
  SHERPA_ONNX_ASSIGN_ATTR_STR(joiner, joiner);

  return c;
}

static SherpaOnnxOnlineZipformer2CtcModelConfig
GetOnlineZipformer2CtcModelConfig(Napi::Object obj) {
  SherpaOnnxOnlineZipformer2CtcModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("zipformer2Ctc") || !obj.Get("zipformer2Ctc").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("zipformer2Ctc").As<Napi::Object>();

  SHERPA_ONNX_ASSIGN_ATTR_STR(model, model);

  return c;
}

static SherpaOnnxOnlineNemoCtcModelConfig GetOnlineNemoCtcModelConfig(
    Napi::Object obj) {
  SherpaOnnxOnlineNemoCtcModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("nemoCtc") || !obj.Get("nemoCtc").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("nemoCtc").As<Napi::Object>();

  SHERPA_ONNX_ASSIGN_ATTR_STR(model, model);

  return c;
}

static SherpaOnnxOnlineToneCtcModelConfig GetOnlineToneCtcModelConfig(
    Napi::Object obj) {
  SherpaOnnxOnlineToneCtcModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("toneCtc") || !obj.Get("toneCtc").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("toneCtc").As<Napi::Object>();

  SHERPA_ONNX_ASSIGN_ATTR_STR(model, model);

  return c;
}

static SherpaOnnxOnlineParaformerModelConfig GetOnlineParaformerModelConfig(
    Napi::Object obj) {
  SherpaOnnxOnlineParaformerModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("paraformer") || !obj.Get("paraformer").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("paraformer").As<Napi::Object>();

  SHERPA_ONNX_ASSIGN_ATTR_STR(encoder, encoder);
  SHERPA_ONNX_ASSIGN_ATTR_STR(decoder, decoder);

  return c;
}

// Also used in ./non-streaming-asr.cc
SherpaOnnxKaldiModelConfig GetKaldiModelConfig(Napi::Object obj) {
  SherpaOnnxKaldiModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("kaldi") || !obj.Get("kaldi").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("kaldi").As<Napi::Object>();
  SHERPA_ONNX_ASSIGN_ATTR_STR(model_dir, modelDir);

  return c;
}

SherpaOnnxOnlineModelConfig GetOnlineModelConfig(Napi::Object obj) {
  SherpaOnnxOnlineModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("modelConfig") || !obj.Get("modelConfig").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("modelConfig").As<Napi::Object>();

  c.transducer = GetOnlineTransducerModelConfig(o);
  c.paraformer = GetOnlineParaformerModelConfig(o);
  c.zipformer2_ctc = GetOnlineZipformer2CtcModelConfig(o);

  SHERPA_ONNX_ASSIGN_ATTR_STR(tokens, tokens);
  SHERPA_ONNX_ASSIGN_ATTR_INT32(num_threads, numThreads);
  SHERPA_ONNX_ASSIGN_ATTR_STR(provider, provider);

  SHERPA_ONNX_ASSIGN_ATTR_BOOL(debug, debug);

  SHERPA_ONNX_ASSIGN_ATTR_STR(model_type, modelType);
  SHERPA_ONNX_ASSIGN_ATTR_STR(modeling_unit, modelingUnit);
  SHERPA_ONNX_ASSIGN_ATTR_STR(bpe_vocab, bpeVocab);
  SHERPA_ONNX_ASSIGN_ATTR_STR(tokens_buf, tokensBuf);
  SHERPA_ONNX_ASSIGN_ATTR_INT32(tokens_buf_size, tokensBufSize);

  c.nemo_ctc = GetOnlineNemoCtcModelConfig(o);
  c.t_one_ctc = GetOnlineToneCtcModelConfig(o);
  c.kaldi = GetKaldiModelConfig(o);

  return c;
}

static SherpaOnnxOnlineCtcFstDecoderConfig GetCtcFstDecoderConfig(
    Napi::Object obj) {
  SherpaOnnxOnlineCtcFstDecoderConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("ctcFstDecoderConfig") ||
      !obj.Get("ctcFstDecoderConfig").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("ctcFstDecoderConfig").As<Napi::Object>();

  SHERPA_ONNX_ASSIGN_ATTR_STR(graph, graph);
  SHERPA_ONNX_ASSIGN_ATTR_INT32(max_active, maxActive);

  return c;
}

// Also used in ./non-streaming-asr.cc
SherpaOnnxHomophoneReplacerConfig GetHomophoneReplacerConfig(Napi::Object obj) {
  SherpaOnnxHomophoneReplacerConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("hr") || !obj.Get("hr").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("hr").As<Napi::Object>();

  SHERPA_ONNX_ASSIGN_ATTR_STR(lexicon, lexicon);
  SHERPA_ONNX_ASSIGN_ATTR_STR(rule_fsts, ruleFsts);

  return c;
}

#if !__OHOS__
static const napi_type_tag kOnlineRecognizerTypeTag = {0x6b2f5a91c4e84d3b,
                                                       0x9a17e3c50d2b8f41};
#endif

struct OnlineRecognizerHandle {
  explicit OnlineRecognizerHandle(const SherpaOnnxOnlineRecognizer *r)
      : recognizer(r) {}

  ~OnlineRecognizerHandle() {
    if (recognizer) {
      SherpaOnnxDestroyOnlineRecognizer(recognizer);
    }
  }

  const SherpaOnnxOnlineRecognizer *recognizer = nullptr;
  // Serializes native decode calls on the same recognizer across worker and
  // main threads because not all backends (for example RKNN or stateful
  // execution providers) are safe for concurrent DecodeStreams calls.
  std::mutex decode_mutex;
};

// Tracks OnlineStream pointers that currently have an in-flight async decode.
// Keeping raw SherpaOnnxOnlineStream* in Napi::External preserves binary
// compatibility with KeywordSpotter and SpeakerEmbeddingExtractor, which also
// pass OnlineStream externals to acceptWaveformOnline / inputFinished.
class ActiveOnlineStreams {
 public:
  static ActiveOnlineStreams &Instance() {
    static ActiveOnlineStreams instance;
    return instance;
  }

  bool TryAcquire(const SherpaOnnxOnlineStream *stream) {
    std::lock_guard<std::mutex> lock(mutex_);
    return active_.insert(stream).second;
  }

  void Release(const SherpaOnnxOnlineStream *stream) {
    std::lock_guard<std::mutex> lock(mutex_);
    active_.erase(stream);
  }

  bool IsBusy(const SherpaOnnxOnlineStream *stream) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return active_.count(stream) != 0;
  }

 private:
  mutable std::mutex mutex_;
  std::unordered_set<const SherpaOnnxOnlineStream *> active_;
};

static bool RejectIfStreamBusy(Napi::Env env,
                               const SherpaOnnxOnlineStream *stream,
                               const char *op) {
  if (ActiveOnlineStreams::Instance().IsBusy(stream)) {
    std::ostringstream os;
    os << "Cannot call " << op
       << " while an async decode operation is in flight for this "
          "OnlineStream.";
    Napi::Error::New(env, os.str()).ThrowAsJavaScriptException();
    return true;
  }
  return false;
}

static Napi::External<OnlineRecognizerHandle> CreateOnlineRecognizerExternal(
    Napi::Env env, const SherpaOnnxOnlineRecognizer *recognizer) {
  auto handle = std::make_unique<OnlineRecognizerHandle>(recognizer);
  Napi::External<OnlineRecognizerHandle> ext =
      Napi::External<OnlineRecognizerHandle>::New(
          env, handle.get(),
          [](Napi::Env /*env*/, OnlineRecognizerHandle *h) { delete h; });
  handle.release();
#if !__OHOS__
  ext.TypeTag(&kOnlineRecognizerTypeTag);
#endif
  return ext;
}

static OnlineRecognizerHandle *GetOnlineRecognizerHandle(
    Napi::Env env, const Napi::Value &val) {
  if (!val.IsExternal()) {
    Napi::TypeError::New(env,
                         "Argument 0 should be an online recognizer pointer.")
        .ThrowAsJavaScriptException();
    return nullptr;
  }

  auto ext = val.As<Napi::External<OnlineRecognizerHandle>>();
#if !__OHOS__
  if (!ext.CheckTypeTag(&kOnlineRecognizerTypeTag)) {
    Napi::TypeError::New(env,
                         "Argument 0 should be an online recognizer pointer.")
        .ThrowAsJavaScriptException();
    return nullptr;
  }
#endif

  OnlineRecognizerHandle *handle = ext.Data();
  if (!handle || !handle->recognizer) {
    Napi::TypeError::New(env, "Invalid online recognizer pointer.")
        .ThrowAsJavaScriptException();
    return nullptr;
  }

  return handle;
}

static void DeleteOnlineRecognizerConfig(SherpaOnnxOnlineRecognizerConfig *c) {
  if (!c) {
    return;
  }

  SHERPA_ONNX_DELETE_C_STR(c->model_config.transducer.encoder);
  SHERPA_ONNX_DELETE_C_STR(c->model_config.transducer.decoder);
  SHERPA_ONNX_DELETE_C_STR(c->model_config.transducer.joiner);

  SHERPA_ONNX_DELETE_C_STR(c->model_config.paraformer.encoder);
  SHERPA_ONNX_DELETE_C_STR(c->model_config.paraformer.decoder);

  SHERPA_ONNX_DELETE_C_STR(c->model_config.t_one_ctc.model);
  SHERPA_ONNX_DELETE_C_STR(c->model_config.nemo_ctc.model);
  SHERPA_ONNX_DELETE_C_STR(c->model_config.zipformer2_ctc.model);
  SHERPA_ONNX_DELETE_C_STR(c->model_config.tokens);
  SHERPA_ONNX_DELETE_C_STR(c->model_config.provider);
  SHERPA_ONNX_DELETE_C_STR(c->model_config.model_type);
  SHERPA_ONNX_DELETE_C_STR(c->model_config.modeling_unit);
  SHERPA_ONNX_DELETE_C_STR(c->model_config.bpe_vocab);
  SHERPA_ONNX_DELETE_C_STR(c->model_config.tokens_buf);
  SHERPA_ONNX_DELETE_C_STR(c->model_config.kaldi.model_dir);
  SHERPA_ONNX_DELETE_C_STR(c->decoding_method);
  SHERPA_ONNX_DELETE_C_STR(c->hotwords_file);
  SHERPA_ONNX_DELETE_C_STR(c->rule_fsts);
  SHERPA_ONNX_DELETE_C_STR(c->rule_fars);
  SHERPA_ONNX_DELETE_C_STR(c->hotwords_buf);
  SHERPA_ONNX_DELETE_C_STR(c->ctc_fst_decoder_config.graph);

  SHERPA_ONNX_DELETE_C_STR(c->hr.lexicon);
  SHERPA_ONNX_DELETE_C_STR(c->hr.rule_fsts);
  delete c;
}

using OnlineRecognizerConfigPtr =
    std::unique_ptr<SherpaOnnxOnlineRecognizerConfig,
                    decltype(&DeleteOnlineRecognizerConfig)>;

static OnlineRecognizerConfigPtr ParseOnlineRecognizerConfig(Napi::Object o) {
  OnlineRecognizerConfigPtr ptr(new SherpaOnnxOnlineRecognizerConfig{},
                                &DeleteOnlineRecognizerConfig);
  SherpaOnnxOnlineRecognizerConfig &c = *ptr;
  memset(&c, 0, sizeof(c));
  c.feat_config = GetFeatureConfig(o);
  c.model_config = GetOnlineModelConfig(o);
  c.hr = GetHomophoneReplacerConfig(o);

  SHERPA_ONNX_ASSIGN_ATTR_STR(decoding_method, decodingMethod);
  SHERPA_ONNX_ASSIGN_ATTR_INT32(max_active_paths, maxActivePaths);

  // enableEndpoint can be either a boolean or an integer
  if (o.Has("enableEndpoint") && (o.Get("enableEndpoint").IsNumber() ||
                                  o.Get("enableEndpoint").IsBoolean())) {
    if (o.Get("enableEndpoint").IsNumber()) {
      c.enable_endpoint =
          o.Get("enableEndpoint").As<Napi::Number>().Int32Value();
    } else {
      c.enable_endpoint = o.Get("enableEndpoint").As<Napi::Boolean>().Value();
    }
  }

  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(rule1_min_trailing_silence,
                                rule1MinTrailingSilence);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(rule2_min_trailing_silence,
                                rule2MinTrailingSilence);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(rule3_min_utterance_length,
                                rule3MinUtteranceLength);
  SHERPA_ONNX_ASSIGN_ATTR_STR(hotwords_file, hotwordsFile);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(hotwords_score, hotwordsScore);
  SHERPA_ONNX_ASSIGN_ATTR_STR(rule_fsts, ruleFsts);
  SHERPA_ONNX_ASSIGN_ATTR_STR(rule_fars, ruleFars);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(blank_penalty, blankPenalty);
  SHERPA_ONNX_ASSIGN_ATTR_STR(hotwords_buf, hotwordsBuf);
  SHERPA_ONNX_ASSIGN_ATTR_INT32(hotwords_buf_size, hotwordsBufSize);

  c.ctc_fst_decoder_config = GetCtcFstDecoderConfig(o);

  return ptr;
}

static Napi::External<OnlineRecognizerHandle> CreateOnlineRecognizerWrapper(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
#if __OHOS__
  if (info.Length() != 1 && info.Length() != 2) {
    std::ostringstream os;
    os << "Expect 1 or 2 arguments. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return {};
  }
#else
  if (info.Length() != 1) {
    std::ostringstream os;
    os << "Expect only 1 argument. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return {};
  }
#endif

  if (!info[0].IsObject()) {
    Napi::TypeError::New(env, "Expect an object as the argument")
        .ThrowAsJavaScriptException();

    return {};
  }

#if __OHOS__
  bool use_resource_manager =
      info.Length() == 2 && !info[1].IsUndefined() && !info[1].IsNull();
  if (use_resource_manager && !info[1].IsObject()) {
    Napi::TypeError::New(
        env, "You should pass a resource manager as the second argument.")
        .ThrowAsJavaScriptException();

    return {};
  }
#endif

  Napi::Object o = info[0].As<Napi::Object>();
  OnlineRecognizerConfigPtr c = ParseOnlineRecognizerConfig(o);
  if (env.IsExceptionPending()) {
    return {};
  }

#if __OHOS__
  const SherpaOnnxOnlineRecognizer *recognizer = nullptr;

  if (use_resource_manager) {
    std::unique_ptr<NativeResourceManager,
                    decltype(&OH_ResourceManager_ReleaseNativeResourceManager)>
        mgr(OH_ResourceManager_InitNativeResourceManager(env, info[1]),
            &OH_ResourceManager_ReleaseNativeResourceManager);

    recognizer = SherpaOnnxCreateOnlineRecognizerOHOS(c.get(), mgr.get());
  } else {
    recognizer = SherpaOnnxCreateOnlineRecognizer(c.get());
  }
#else
  const SherpaOnnxOnlineRecognizer *recognizer =
      SherpaOnnxCreateOnlineRecognizer(c.get());
#endif
  c.reset();

  if (!recognizer) {
    Napi::TypeError::New(
        env, ConfigErrorMessage(info[0], "Failed to create online recognizer."))
        .ThrowAsJavaScriptException();

    return {};
  }

  return CreateOnlineRecognizerExternal(env, recognizer);
}

class CreateOnlineRecognizerAsyncWorker : public Napi::AsyncWorker {
 public:
  CreateOnlineRecognizerAsyncWorker(const Napi::Env &env,
                                    OnlineRecognizerConfigPtr cfg,
                                    const Napi::Promise::Deferred &deferred,
                                    const std::string &error_message)
      : Napi::AsyncWorker(env),
        cfg_(std::move(cfg)),
        deferred_(deferred),
        error_message_(error_message) {}

  ~CreateOnlineRecognizerAsyncWorker() override {
    cfg_.reset();
    if (recognizer_) {
      SherpaOnnxDestroyOnlineRecognizer(recognizer_);
      recognizer_ = nullptr;
    }
  }

  void Execute() override {
    try {
      recognizer_ = SherpaOnnxCreateOnlineRecognizer(cfg_.get());
    } catch (const std::exception &e) {
      cfg_.reset();
      SetError(e.what());
      return;
    } catch (...) {
      cfg_.reset();
      SetError(error_message_);
      return;
    }

    cfg_.reset();

    if (!recognizer_) {
      SetError(error_message_);
    }
  }

  void OnOK() override {
    const SherpaOnnxOnlineRecognizer *r = recognizer_;
    recognizer_ = nullptr;
    deferred_.Resolve(CreateOnlineRecognizerExternal(Env(), r));
  }

  void OnError(const Napi::Error &e) override { deferred_.Reject(e.Value()); }

 private:
  OnlineRecognizerConfigPtr cfg_;
  const SherpaOnnxOnlineRecognizer *recognizer_ = nullptr;
  Napi::Promise::Deferred deferred_;
  std::string error_message_;
};

static Napi::Value CreateOnlineRecognizerAsyncWrapper(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() != 1 || !info[0].IsObject()) {
    Napi::TypeError::New(env, "Expected config object")
        .ThrowAsJavaScriptException();
    return env.Null();
  }

  Napi::Promise::Deferred deferred = Napi::Promise::Deferred::New(env);

  const std::string error_message =
      ConfigErrorMessage(info[0], "Failed to create online recognizer.");

  OnlineRecognizerConfigPtr cfg =
      ParseOnlineRecognizerConfig(info[0].As<Napi::Object>());
  if (env.IsExceptionPending()) {
    return env.Null();
  }

  auto *worker = new CreateOnlineRecognizerAsyncWorker(
      env, std::move(cfg), deferred, error_message);
  try {
    worker->Queue();
  } catch (...) {
    delete worker;
    throw;
  }

  return deferred.Promise();
}

static Napi::External<SherpaOnnxOnlineStream> CreateOnlineStreamWrapper(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() != 1) {
    std::ostringstream os;
    os << "Expect only 1 argument. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return {};
  }

  OnlineRecognizerHandle *handle = GetOnlineRecognizerHandle(env, info[0]);
  if (!handle) {
    return {};
  }

  const SherpaOnnxOnlineStream *stream =
      SherpaOnnxCreateOnlineStream(handle->recognizer);

  if (!stream) {
    Napi::Error::New(env, "Failed to create online ASR stream.")
        .ThrowAsJavaScriptException();
    return {};
  }

  return Napi::External<SherpaOnnxOnlineStream>::New(
      env, const_cast<SherpaOnnxOnlineStream *>(stream),
      [](Napi::Env env, SherpaOnnxOnlineStream *stream) {
        SherpaOnnxDestroyOnlineStream(stream);
      });
}

static void AcceptWaveformWrapper(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();

  if (info.Length() != 2) {
    std::ostringstream os;
    os << "Expect only 2 arguments. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return;
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env, "Argument 0 should be an online stream pointer.")
        .ThrowAsJavaScriptException();

    return;
  }

  const SherpaOnnxOnlineStream *stream =
      info[0].As<Napi::External<SherpaOnnxOnlineStream>>().Data();

  if (!info[1].IsObject()) {
    Napi::TypeError::New(env, "Argument 1 should be an object")
        .ThrowAsJavaScriptException();

    return;
  }

  Napi::Object obj = info[1].As<Napi::Object>();

  if (!obj.Has("samples")) {
    Napi::TypeError::New(env, "The argument object should have a field samples")
        .ThrowAsJavaScriptException();

    return;
  }

  Napi::Value samples_val = obj.Get("samples");
  if (!samples_val.IsTypedArray()) {
    Napi::TypeError::New(env, "The object['samples'] should be a typed array")
        .ThrowAsJavaScriptException();

    return;
  }

  if (!obj.Has("sampleRate")) {
    Napi::TypeError::New(env,
                         "The argument object should have a field sampleRate")
        .ThrowAsJavaScriptException();

    return;
  }

  Napi::Value sample_rate_val = obj.Get("sampleRate");
  if (!sample_rate_val.IsNumber()) {
    Napi::TypeError::New(env, "The object['samples'] should be a number")
        .ThrowAsJavaScriptException();

    return;
  }

  Napi::Float32Array samples = samples_val.As<Napi::Float32Array>();
  int32_t sample_rate = sample_rate_val.As<Napi::Number>().Int32Value();
  int32_t num_samples = GetFloat32ArrayElementLength(samples);

  // Check busy state after all JS property reads so a getter cannot start an
  // async decode mid-call and bypass the guard.
  if (RejectIfStreamBusy(env, stream, "acceptWaveform")) {
    return;
  }

  SherpaOnnxOnlineStreamAcceptWaveform(stream, sample_rate, samples.Data(),
                                       num_samples);
}

static void OnlineStreamSetOptionWrapper(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();

  if (info.Length() != 3) {
    std::ostringstream os;
    os << "Expect 3 arguments. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return;
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env, "Argument 0 should be an online stream pointer.")
        .ThrowAsJavaScriptException();

    return;
  }

  if (!info[1].IsString() || !info[2].IsString()) {
    Napi::TypeError::New(env, "Arguments 1 and 2 should be strings.")
        .ThrowAsJavaScriptException();

    return;
  }

  const SherpaOnnxOnlineStream *stream =
      info[0].As<Napi::External<SherpaOnnxOnlineStream>>().Data();

  if (RejectIfStreamBusy(env, stream, "setOption")) {
    return;
  }

  std::string key = info[1].As<Napi::String>().Utf8Value();
  std::string value = info[2].As<Napi::String>().Utf8Value();
  SherpaOnnxOnlineStreamSetOption(stream, key.c_str(), value.c_str());
}

static Napi::String OnlineStreamGetOptionWrapper(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();

  if (info.Length() != 2) {
    std::ostringstream os;
    os << "Expect only 2 arguments. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return {};
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env, "Argument 0 should be an online stream pointer.")
        .ThrowAsJavaScriptException();

    return {};
  }

  if (!info[1].IsString()) {
    Napi::TypeError::New(env, "Argument 1 should be a string.")
        .ThrowAsJavaScriptException();

    return {};
  }

  const SherpaOnnxOnlineStream *stream =
      info[0].As<Napi::External<SherpaOnnxOnlineStream>>().Data();

  if (RejectIfStreamBusy(env, stream, "getOption")) {
    return {};
  }

  std::string key = info[1].As<Napi::String>().Utf8Value();

  // The returned pointer is owned by the stream and is an empty string if the
  // option has not been set, so copy it into a JS string right away.
  const char *value = SherpaOnnxOnlineStreamGetOption(stream, key.c_str());

  return Napi::String::New(env, value ? value : "");
}

static Napi::Boolean OnlineStreamHasOptionWrapper(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();

  if (info.Length() != 2) {
    std::ostringstream os;
    os << "Expect only 2 arguments. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return {};
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env, "Argument 0 should be an online stream pointer.")
        .ThrowAsJavaScriptException();

    return {};
  }

  if (!info[1].IsString()) {
    Napi::TypeError::New(env, "Argument 1 should be a string.")
        .ThrowAsJavaScriptException();

    return {};
  }

  const SherpaOnnxOnlineStream *stream =
      info[0].As<Napi::External<SherpaOnnxOnlineStream>>().Data();

  if (RejectIfStreamBusy(env, stream, "hasOption")) {
    return {};
  }

  std::string key = info[1].As<Napi::String>().Utf8Value();

  int32_t has_option = SherpaOnnxOnlineStreamHasOption(stream, key.c_str());

  return Napi::Boolean::New(env, has_option);
}

static Napi::Boolean IsOnlineStreamReadyWrapper(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() != 2) {
    std::ostringstream os;
    os << "Expect only 2 arguments. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return {};
  }

  OnlineRecognizerHandle *handle = GetOnlineRecognizerHandle(env, info[0]);
  if (!handle) {
    return {};
  }

  if (!info[1].IsExternal()) {
    Napi::TypeError::New(env, "Argument 1 should be an online stream pointer.")
        .ThrowAsJavaScriptException();

    return {};
  }

  const SherpaOnnxOnlineStream *stream =
      info[1].As<Napi::External<SherpaOnnxOnlineStream>>().Data();

  if (RejectIfStreamBusy(env, stream, "isReady")) {
    return {};
  }

  int32_t is_ready = SherpaOnnxIsOnlineStreamReady(handle->recognizer, stream);

  return Napi::Boolean::New(env, is_ready);
}

class DecodeOnlineStreamAsyncWorker : public Napi::AsyncWorker {
 public:
  DecodeOnlineStreamAsyncWorker(
      Napi::Env env, Napi::External<OnlineRecognizerHandle> recognizer,
      Napi::External<SherpaOnnxOnlineStream> stream,
      Napi::Promise::Deferred deferred)
      : Napi::AsyncWorker(env),
        recognizer_handle_(recognizer.Data()),
        stream_(stream.Data()),
        // Keep both External handles alive until OnOK()/OnError() runs on the
        // JavaScript thread so GC cannot destroy the native objects while
        // Execute() is queued or running.
        recognizer_ref_(Napi::Persistent(recognizer)),
        stream_ref_(Napi::Persistent(stream)),
        deferred_(deferred) {}

  ~DecodeOnlineStreamAsyncWorker() override { ReleaseStream(); }

  void Execute() override {
    try {
      std::lock_guard<std::mutex> lock(recognizer_handle_->decode_mutex);
      SherpaOnnxDecodeOnlineStream(recognizer_handle_->recognizer, stream_);
    } catch (const std::exception &e) {
      SetError(e.what());
    } catch (...) {
      SetError("Unknown error while decoding online stream.");
    }
  }

  void OnOK() override {
    ReleaseStream();
    recognizer_ref_.Reset();
    stream_ref_.Reset();
    deferred_.Resolve(Env().Undefined());
  }

  void OnError(const Napi::Error &e) override {
    ReleaseStream();
    recognizer_ref_.Reset();
    stream_ref_.Reset();
    deferred_.Reject(e.Value());
  }

 private:
  void ReleaseStream() {
    if (stream_acquired_) {
      ActiveOnlineStreams::Instance().Release(stream_);
      stream_acquired_ = false;
    }
  }

  OnlineRecognizerHandle *recognizer_handle_;
  const SherpaOnnxOnlineStream *stream_;
  Napi::Reference<Napi::External<OnlineRecognizerHandle>> recognizer_ref_;
  Napi::Reference<Napi::External<SherpaOnnxOnlineStream>> stream_ref_;
  Napi::Promise::Deferred deferred_;
  bool stream_acquired_ = true;
};

static Napi::Value DecodeOnlineStreamAsyncWrapper(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() != 2) {
    std::ostringstream os;
    os << "Expect only 2 arguments. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return env.Null();
  }

  OnlineRecognizerHandle *handle = GetOnlineRecognizerHandle(env, info[0]);
  if (!handle) {
    return env.Null();
  }

  if (!info[1].IsExternal()) {
    Napi::TypeError::New(env, "Argument 1 should be an online stream pointer.")
        .ThrowAsJavaScriptException();

    return env.Null();
  }

  Napi::External<OnlineRecognizerHandle> recognizer =
      info[0].As<Napi::External<OnlineRecognizerHandle>>();
  Napi::External<SherpaOnnxOnlineStream> stream_ext =
      info[1].As<Napi::External<SherpaOnnxOnlineStream>>();
  const SherpaOnnxOnlineStream *stream = stream_ext.Data();
  if (!stream) {
    Napi::TypeError::New(env, "Invalid online stream pointer.")
        .ThrowAsJavaScriptException();

    return env.Null();
  }

  Napi::Promise::Deferred deferred = Napi::Promise::Deferred::New(env);
  if (!ActiveOnlineStreams::Instance().TryAcquire(stream)) {
    deferred.Reject(
        Napi::Error::New(
            env,
            "An async decode operation is already in flight for this "
            "OnlineStream.")
            .Value());
    return deferred.Promise();
  }

  DecodeOnlineStreamAsyncWorker *worker = nullptr;
  try {
    worker = new DecodeOnlineStreamAsyncWorker(env, recognizer, stream_ext,
                                               deferred);
  } catch (...) {
    ActiveOnlineStreams::Instance().Release(stream);
    throw;
  }

  try {
    worker->Queue();
  } catch (...) {
    delete worker;
    throw;
  }

  return deferred.Promise();
}

static void DecodeOnlineStreamWrapper(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() != 2) {
    std::ostringstream os;
    os << "Expect only 2 arguments. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return;
  }

  OnlineRecognizerHandle *handle = GetOnlineRecognizerHandle(env, info[0]);
  if (!handle) {
    return;
  }

  if (!info[1].IsExternal()) {
    Napi::TypeError::New(env, "Argument 1 should be an online stream pointer.")
        .ThrowAsJavaScriptException();

    return;
  }

  const SherpaOnnxOnlineStream *stream =
      info[1].As<Napi::External<SherpaOnnxOnlineStream>>().Data();

  if (RejectIfStreamBusy(env, stream, "decode")) {
    return;
  }

  std::lock_guard<std::mutex> lock(handle->decode_mutex);
  SherpaOnnxDecodeOnlineStream(handle->recognizer, stream);
}

static void DecodeMultipleOnlineStreamsWrapper(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() != 2) {
    std::ostringstream os;
    os << "Expect only 2 arguments. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return;
  }

  OnlineRecognizerHandle *handle = GetOnlineRecognizerHandle(env, info[0]);
  if (!handle) {
    return;
  }

  if (!info[1].IsArray()) {
    Napi::TypeError::New(
        env, "Argument 1 should be an array of online stream pointers.")
        .ThrowAsJavaScriptException();

    return;
  }

  Napi::Array arr = info[1].As<Napi::Array>();

  std::vector<const SherpaOnnxOnlineStream *> streams;
  streams.reserve(arr.Length());

  for (uint32_t i = 0; i != arr.Length(); ++i) {
    Napi::Value v = arr.Get(i);
    if (!v.IsExternal()) {
      std::ostringstream os;
      os << "Element " << i << " should be an online stream pointer.";

      Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

      return;
    }

    streams.push_back(v.As<Napi::External<SherpaOnnxOnlineStream>>().Data());
  }

  if (streams.empty()) {
    return;
  }

  // Check every stream after reading all array elements so a JS element getter
  // cannot start an async decode mid-loop and bypass the guard.
  for (const SherpaOnnxOnlineStream *stream : streams) {
    if (RejectIfStreamBusy(env, stream, "decodeStreams")) {
      return;
    }
  }

  std::lock_guard<std::mutex> lock(handle->decode_mutex);
  SherpaOnnxDecodeMultipleOnlineStreams(handle->recognizer, streams.data(),
                                        static_cast<int32_t>(streams.size()));
}

static Napi::String GetOnlineStreamResultAsJsonWrapper(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() != 2) {
    std::ostringstream os;
    os << "Expect only 2 arguments. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return {};
  }

  OnlineRecognizerHandle *handle = GetOnlineRecognizerHandle(env, info[0]);
  if (!handle) {
    return {};
  }

  if (!info[1].IsExternal()) {
    Napi::TypeError::New(env, "Argument 1 should be an online stream pointer.")
        .ThrowAsJavaScriptException();

    return {};
  }

  const SherpaOnnxOnlineStream *stream =
      info[1].As<Napi::External<SherpaOnnxOnlineStream>>().Data();

  if (RejectIfStreamBusy(env, stream, "getResult")) {
    return {};
  }

  const char *json =
      SherpaOnnxGetOnlineStreamResultAsJson(handle->recognizer, stream);
  Napi::String s = Napi::String::New(env, json ? json : "{}");

  SherpaOnnxDestroyOnlineStreamResultJson(json);

  return s;
}

static void InputFinishedWrapper(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();

  if (info.Length() != 1) {
    std::ostringstream os;
    os << "Expect only 1 argument. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return;
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env, "Argument 0 should be an online stream pointer.")
        .ThrowAsJavaScriptException();

    return;
  }

  const SherpaOnnxOnlineStream *stream =
      info[0].As<Napi::External<SherpaOnnxOnlineStream>>().Data();

  if (RejectIfStreamBusy(env, stream, "inputFinished")) {
    return;
  }

  SherpaOnnxOnlineStreamInputFinished(stream);
}

static void ResetOnlineStreamWrapper(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() != 2) {
    std::ostringstream os;
    os << "Expect only 2 arguments. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return;
  }

  OnlineRecognizerHandle *handle = GetOnlineRecognizerHandle(env, info[0]);
  if (!handle) {
    return;
  }

  if (!info[1].IsExternal()) {
    Napi::TypeError::New(env, "Argument 1 should be an online stream pointer.")
        .ThrowAsJavaScriptException();

    return;
  }

  const SherpaOnnxOnlineStream *stream =
      info[1].As<Napi::External<SherpaOnnxOnlineStream>>().Data();

  if (RejectIfStreamBusy(env, stream, "reset")) {
    return;
  }

  SherpaOnnxOnlineStreamReset(handle->recognizer, stream);
}

static Napi::Boolean IsEndpointWrapper(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() != 2) {
    std::ostringstream os;
    os << "Expect only 2 arguments. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return {};
  }

  OnlineRecognizerHandle *handle = GetOnlineRecognizerHandle(env, info[0]);
  if (!handle) {
    return {};
  }

  if (!info[1].IsExternal()) {
    Napi::TypeError::New(env, "Argument 1 should be an online stream pointer.")
        .ThrowAsJavaScriptException();

    return {};
  }

  const SherpaOnnxOnlineStream *stream =
      info[1].As<Napi::External<SherpaOnnxOnlineStream>>().Data();

  if (RejectIfStreamBusy(env, stream, "isEndpoint")) {
    return {};
  }

  int32_t is_endpoint =
      SherpaOnnxOnlineStreamIsEndpoint(handle->recognizer, stream);

  return Napi::Boolean::New(env, is_endpoint);
}

static Napi::External<SherpaOnnxDisplay> CreateDisplayWrapper(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() != 1) {
    std::ostringstream os;
    os << "Expect only 1 argument. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return {};
  }

  if (!info[0].IsNumber()) {
    Napi::TypeError::New(env, "Expect a number as the argument")
        .ThrowAsJavaScriptException();

    return {};
  }
  int32_t max_word_per_line = info[0].As<Napi::Number>().Int32Value();

  const SherpaOnnxDisplay *display = SherpaOnnxCreateDisplay(max_word_per_line);

  return Napi::External<SherpaOnnxDisplay>::New(
      env, const_cast<SherpaOnnxDisplay *>(display),
      [](Napi::Env env, SherpaOnnxDisplay *display) {
        SherpaOnnxDestroyDisplay(display);
      });
}

static void PrintWrapper(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();

  if (info.Length() != 3) {
    std::ostringstream os;
    os << "Expect only 3 arguments. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return;
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env, "Argument 0 should be an online stream pointer.")
        .ThrowAsJavaScriptException();

    return;
  }

  if (!info[1].IsNumber()) {
    Napi::TypeError::New(env, "Argument 1 should be a number.")
        .ThrowAsJavaScriptException();

    return;
  }

  if (!info[2].IsString()) {
    Napi::TypeError::New(env, "Argument 2 should be a string.")
        .ThrowAsJavaScriptException();

    return;
  }

  const SherpaOnnxDisplay *display =
      info[0].As<Napi::External<SherpaOnnxDisplay>>().Data();

  int32_t idx = info[1].As<Napi::Number>().Int32Value();

  Napi::String text = info[2].As<Napi::String>();
  std::string s = text.Utf8Value();
  SherpaOnnxPrint(display, idx, s.c_str());
}

void InitStreamingAsr(Napi::Env env, Napi::Object exports) {
  exports.Set(Napi::String::New(env, "createOnlineRecognizer"),
              Napi::Function::New(env, CreateOnlineRecognizerWrapper));

  exports.Set(Napi::String::New(env, "createOnlineRecognizerAsync"),
              Napi::Function::New(env, CreateOnlineRecognizerAsyncWrapper));

  exports.Set(Napi::String::New(env, "createOnlineStream"),
              Napi::Function::New(env, CreateOnlineStreamWrapper));

  exports.Set(Napi::String::New(env, "acceptWaveformOnline"),
              Napi::Function::New(env, AcceptWaveformWrapper));

  exports.Set(Napi::String::New(env, "onlineStreamSetOption"),
              Napi::Function::New(env, OnlineStreamSetOptionWrapper));

  exports.Set(Napi::String::New(env, "onlineStreamGetOption"),
              Napi::Function::New(env, OnlineStreamGetOptionWrapper));

  exports.Set(Napi::String::New(env, "onlineStreamHasOption"),
              Napi::Function::New(env, OnlineStreamHasOptionWrapper));

  exports.Set(Napi::String::New(env, "isOnlineStreamReady"),
              Napi::Function::New(env, IsOnlineStreamReadyWrapper));

  exports.Set(Napi::String::New(env, "decodeOnlineStream"),
              Napi::Function::New(env, DecodeOnlineStreamWrapper));

  exports.Set(Napi::String::New(env, "decodeOnlineStreamAsync"),
              Napi::Function::New(env, DecodeOnlineStreamAsyncWrapper));

  exports.Set(Napi::String::New(env, "decodeMultipleOnlineStreams"),
              Napi::Function::New(env, DecodeMultipleOnlineStreamsWrapper));

  exports.Set(Napi::String::New(env, "getOnlineStreamResultAsJson"),
              Napi::Function::New(env, GetOnlineStreamResultAsJsonWrapper));

  exports.Set(Napi::String::New(env, "inputFinished"),
              Napi::Function::New(env, InputFinishedWrapper));

  exports.Set(Napi::String::New(env, "reset"),
              Napi::Function::New(env, ResetOnlineStreamWrapper));

  exports.Set(Napi::String::New(env, "isEndpoint"),
              Napi::Function::New(env, IsEndpointWrapper));

  exports.Set(Napi::String::New(env, "createDisplay"),
              Napi::Function::New(env, CreateDisplayWrapper));

  exports.Set(Napi::String::New(env, "print"),
              Napi::Function::New(env, PrintWrapper));
}
