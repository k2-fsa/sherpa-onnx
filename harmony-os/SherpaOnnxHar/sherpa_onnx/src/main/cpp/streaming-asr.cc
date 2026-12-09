// scripts/node-addon-api/src/streaming-asr.cc
//
// Copyright (c)  2024  Xiaomi Corporation
#include <algorithm>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#include "macros.h"  // NOLINT
#include "napi.h"    // NOLINT
#include "sherpa-onnx/c-api/c-api.h"
#include "typed-array.h"  // NOLINT

namespace {
// The sherpa-onnx C API is not safe for concurrent decode calls on the same
// recognizer (even on different streams), so at most one
// DecodeOnlineStreamAsyncWorker may be in flight per recognizer. Conflicting
// decodeAsync calls are rejected with a promise rejection; synchronous
// decode()/decodeStreams() calls that would overlap a pending decodeAsync
// throw instead.
std::mutex g_online_decode_mutex;
std::unordered_set<const SherpaOnnxOnlineRecognizer *> g_online_decode_busy;

// While a decodeAsync is in flight for a stream, mutating that stream
// (acceptWaveform, inputFinished, reset, setOption) or reading its result
// races with the decode thread, so those calls throw.
std::unordered_set<const SherpaOnnxOnlineStream *> g_online_stream_busy;
}  // namespace

// Throws a JavaScript exception if the given stream has a decodeAsync call
// in flight. Returns false in that case and the caller must return at once.
static bool CheckStreamNotBusy(Napi::Env env,
                                const SherpaOnnxOnlineStream *stream) {
  std::lock_guard<std::mutex> lock(g_online_decode_mutex);
  if (g_online_stream_busy.count(stream) != 0) {
    Napi::Error::New(env,
                     "The stream has a pending decodeAsync call. Await it "
                     "before calling other stream methods.")
        .ThrowAsJavaScriptException();
    return false;
  }
  return true;
}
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

// Also used by the async recognizer factory below.
static SherpaOnnxOnlineRecognizerConfig ParseOnlineRecognizerConfig(
    Napi::Object o) {
  SherpaOnnxOnlineRecognizerConfig c;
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

  return c;
}

// Frees the strings strdup'ed by SHERPA_ONNX_ASSIGN_ATTR_STR during parsing.
static void FreeOnlineRecognizerConfig(SherpaOnnxOnlineRecognizerConfig *c) {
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
}

static Napi::External<SherpaOnnxOnlineRecognizer> CreateOnlineRecognizerWrapper(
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
  SherpaOnnxOnlineRecognizerConfig c = ParseOnlineRecognizerConfig(o);

#if __OHOS__
  const SherpaOnnxOnlineRecognizer *recognizer = nullptr;

  if (use_resource_manager) {
    std::unique_ptr<NativeResourceManager,
                    decltype(&OH_ResourceManager_ReleaseNativeResourceManager)>
        mgr(OH_ResourceManager_InitNativeResourceManager(env, info[1]),
            &OH_ResourceManager_ReleaseNativeResourceManager);

    recognizer = SherpaOnnxCreateOnlineRecognizerOHOS(&c, mgr.get());
  } else {
    recognizer = SherpaOnnxCreateOnlineRecognizer(&c);
  }
#else
  const SherpaOnnxOnlineRecognizer *recognizer =
      SherpaOnnxCreateOnlineRecognizer(&c);
#endif
  FreeOnlineRecognizerConfig(&c);

  if (!recognizer) {
    Napi::TypeError::New(
        env, ConfigErrorMessage(info[0], "Failed to create online recognizer."))
        .ThrowAsJavaScriptException();

    return {};
  }

  return Napi::External<SherpaOnnxOnlineRecognizer>::New(
      env, const_cast<SherpaOnnxOnlineRecognizer *>(recognizer),
      [](Napi::Env env, SherpaOnnxOnlineRecognizer *recognizer) {
        SherpaOnnxDestroyOnlineRecognizer(recognizer);
      });
}

class CreateOnlineRecognizerAsyncWorker : public Napi::AsyncWorker {
 public:
  CreateOnlineRecognizerAsyncWorker(
      const Napi::Env &env, const SherpaOnnxOnlineRecognizerConfig &cfg,
      const Napi::Promise::Deferred &deferred,
      const std::string &error_message)
      : Napi::AsyncWorker(env), cfg_(cfg), deferred_(deferred),
        error_message_(error_message) {}

  void Execute() override {
    recognizer_ = SherpaOnnxCreateOnlineRecognizer(&cfg_);
    FreeOnlineRecognizerConfig(&cfg_);

    if (!recognizer_) {
      SetError(error_message_);
    }
  }

  void OnOK() override {
    Napi::Env env = Env();

    deferred_.Resolve(Napi::External<SherpaOnnxOnlineRecognizer>::New(
        env, const_cast<SherpaOnnxOnlineRecognizer *>(recognizer_),
        [](Napi::Env /*env*/, SherpaOnnxOnlineRecognizer *r) {
          SherpaOnnxDestroyOnlineRecognizer(r);
        }));
  }

  void OnError(const Napi::Error &e) override { deferred_.Reject(e.Value()); }

 private:
  SherpaOnnxOnlineRecognizerConfig cfg_;
  const SherpaOnnxOnlineRecognizer *recognizer_ = nullptr;
  Napi::Promise::Deferred deferred_;
  std::string error_message_;
};

static Napi::Value CreateOnlineRecognizerAsyncWrapper(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() != 1) {
    std::ostringstream os;
    os << "Expect only 1 argument. Given: " << info.Length();
    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();
    return env.Null();
  }

  if (!info[0].IsObject()) {
    Napi::TypeError::New(env, "Expect an object as the argument")
        .ThrowAsJavaScriptException();
    return env.Null();
  }

  const std::string error_message = ConfigErrorMessage(
      info[0], "Failed to create online recognizer.");

  SherpaOnnxOnlineRecognizerConfig cfg =
      ParseOnlineRecognizerConfig(info[0].As<Napi::Object>());

  Napi::Promise::Deferred deferred = Napi::Promise::Deferred::New(env);

  auto *worker =
      new CreateOnlineRecognizerAsyncWorker(env, cfg, deferred, error_message);
  worker->Queue();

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

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(
        env,
        "You should pass an online recognizer pointer as the only argument")
        .ThrowAsJavaScriptException();

    return {};
  }

  const SherpaOnnxOnlineRecognizer *recognizer =
      info[0].As<Napi::External<SherpaOnnxOnlineRecognizer>>().Data();

  const SherpaOnnxOnlineStream *stream =
      SherpaOnnxCreateOnlineStream(recognizer);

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

  if (!obj.Get("samples").IsTypedArray()) {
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

  if (!obj.Get("sampleRate").IsNumber()) {
    Napi::TypeError::New(env, "The object['samples'] should be a number")
        .ThrowAsJavaScriptException();

    return;
  }

  Napi::Float32Array samples = obj.Get("samples").As<Napi::Float32Array>();
  int32_t sample_rate = obj.Get("sampleRate").As<Napi::Number>().Int32Value();

  if (!CheckStreamNotBusy(env, stream)) {
    return;
  }

  SherpaOnnxOnlineStreamAcceptWaveform(stream, sample_rate, samples.Data(),
                                       GetFloat32ArrayElementLength(samples));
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

  std::string key = info[1].As<Napi::String>().Utf8Value();
  std::string value = info[2].As<Napi::String>().Utf8Value();

  if (!CheckStreamNotBusy(env, stream)) {
    return;
  }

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

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env,
                         "Argument 0 should be an online recognizer pointer.")
        .ThrowAsJavaScriptException();

    return {};
  }

  if (!info[1].IsExternal()) {
    Napi::TypeError::New(env, "Argument 1 should be an online stream pointer.")
        .ThrowAsJavaScriptException();

    return {};
  }

  const SherpaOnnxOnlineRecognizer *recognizer =
      info[0].As<Napi::External<SherpaOnnxOnlineRecognizer>>().Data();

  const SherpaOnnxOnlineStream *stream =
      info[1].As<Napi::External<SherpaOnnxOnlineStream>>().Data();

  int32_t is_ready = SherpaOnnxIsOnlineStreamReady(recognizer, stream);

  return Napi::Boolean::New(env, is_ready);
}

static void DecodeOnlineStreamWrapper(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() != 2) {
    std::ostringstream os;
    os << "Expect only 2 arguments. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return;
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env,
                         "Argument 0 should be an online recognizer pointer.")
        .ThrowAsJavaScriptException();

    return;
  }

  if (!info[1].IsExternal()) {
    Napi::TypeError::New(env, "Argument 1 should be an online stream pointer.")
        .ThrowAsJavaScriptException();

    return;
  }

  const SherpaOnnxOnlineRecognizer *recognizer =
      info[0].As<Napi::External<SherpaOnnxOnlineRecognizer>>().Data();

  const SherpaOnnxOnlineStream *stream =
      info[1].As<Napi::External<SherpaOnnxOnlineStream>>().Data();

  {
    // Reject a synchronous decode that would overlap a pending
    // decodeAsync, including a stream driven through a second recognizer.
    std::lock_guard<std::mutex> lock(g_online_decode_mutex);
    if (g_online_stream_busy.count(stream) != 0) {
      Napi::Error::New(env,
                       "The stream has a pending decodeAsync call. Await it "
                       "before calling decode again.")
          .ThrowAsJavaScriptException();
      return;
    }
    if (!g_online_decode_busy.insert(recognizer).second) {
      Napi::Error::New(env,
                       "Another decode is already in flight for this "
                       "recognizer. Await it before calling decode again.")
          .ThrowAsJavaScriptException();
      return;
    }
  }

  SherpaOnnxDecodeOnlineStream(recognizer, stream);

  {
    std::lock_guard<std::mutex> lock(g_online_decode_mutex);
    g_online_decode_busy.erase(recognizer);
  }
}

class DecodeOnlineStreamAsyncWorker : public Napi::AsyncWorker {
 public:
  DecodeOnlineStreamAsyncWorker(
      Napi::Env env, Napi::External<SherpaOnnxOnlineRecognizer> recognizer,
      Napi::External<SherpaOnnxOnlineStream> stream,
      Napi::Promise::Deferred deferred)
      : Napi::AsyncWorker(env),
        recognizer_(recognizer.Data()),
        stream_(stream.Data()),
        // Keep the two External handles alive for the whole worker: their
        // finalizers free the native objects, so without these references
        // a garbage collection during Execute() would free them under us.
        // The references are released on the JavaScript thread in OnOK()/
        // OnError().
        recognizer_ref_(Napi::Persistent(recognizer)),
        stream_ref_(Napi::Persistent(stream)),
        deferred_(deferred) {}

  void Execute() override {
    try {
      SherpaOnnxDecodeOnlineStream(recognizer_, stream_);
    } catch (const std::exception &e) {
      SetError(e.what());
    }
  }

  void OnOK() override {
    const char *json =
        SherpaOnnxGetOnlineStreamResultAsJson(recognizer_, stream_);

    {
      std::lock_guard<std::mutex> lock(g_online_decode_mutex);
      g_online_decode_busy.erase(recognizer_);
      g_online_stream_busy.erase(stream_);
    }

    recognizer_ref_.Reset();
    stream_ref_.Reset();

    Napi::String s = Napi::String::New(Env(), json);
    SherpaOnnxDestroyOnlineStreamResultJson(json);
    deferred_.Resolve(s);
  }

  void OnError(const Napi::Error &e) override {
    {
      std::lock_guard<std::mutex> lock(g_online_decode_mutex);
      g_online_decode_busy.erase(recognizer_);
      g_online_stream_busy.erase(stream_);
    }

    recognizer_ref_.Reset();
    stream_ref_.Reset();

    deferred_.Reject(e.Value());
  }

 private:
  const SherpaOnnxOnlineRecognizer *recognizer_;
  const SherpaOnnxOnlineStream *stream_;
  Napi::Reference<Napi::External<SherpaOnnxOnlineRecognizer>> recognizer_ref_;
  Napi::Reference<Napi::External<SherpaOnnxOnlineStream>> stream_ref_;
  Napi::Promise::Deferred deferred_;
};

static Napi::Value DecodeOnlineStreamAsyncWrapper(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();

  if (info.Length() != 2) {
    std::ostringstream os;
    os << "Expect 2 arguments. Given: " << info.Length();
    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();
    return env.Null();
  }

  if (!info[0].IsExternal() || !info[1].IsExternal()) {
    Napi::TypeError::New(env,
                         "Expected recognizer and stream as external pointers")
        .ThrowAsJavaScriptException();
    return env.Null();
  }

  Napi::External<SherpaOnnxOnlineRecognizer> recognizer =
      info[0].As<Napi::External<SherpaOnnxOnlineRecognizer>>();

  Napi::External<SherpaOnnxOnlineStream> stream =
      info[1].As<Napi::External<SherpaOnnxOnlineStream>>();

  Napi::Promise::Deferred deferred = Napi::Promise::Deferred::New(env);

  {
    std::lock_guard<std::mutex> lock(g_online_decode_mutex);
    // Check the stream marker first: a stream driven through a second
    // recognizer would bypass the per-recognizer gate below.
    if (g_online_stream_busy.count(stream.Data()) != 0) {
      deferred.Reject(Napi::Error::New(
          env,
          "The stream already has a pending decodeAsync call. Await it "
          "before calling decodeAsync again.")
          .Value());
      return deferred.Promise();
    }
    // The C API does not support concurrent decodes on one recognizer (even
    // on different streams), so reject conflicting calls instead of racing.
    if (!g_online_decode_busy.insert(recognizer.Data()).second) {
      deferred.Reject(Napi::Error::New(
          env,
          "Another decode is already in flight for this recognizer. "
          "Await it before calling decodeAsync again.")
          .Value());
      return deferred.Promise();
    }
    g_online_stream_busy.insert(stream.Data());
  }

  // no need to free worker by ourselves
  auto worker =
      new DecodeOnlineStreamAsyncWorker(env, recognizer, stream, deferred);

  worker->Queue();

  return deferred.Promise();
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

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env,
                         "Argument 0 should be an online recognizer pointer.")
        .ThrowAsJavaScriptException();

    return;
  }

  if (!info[1].IsArray()) {
    Napi::TypeError::New(
        env, "Argument 1 should be an array of online stream pointers.")
        .ThrowAsJavaScriptException();

    return;
  }

  const SherpaOnnxOnlineRecognizer *recognizer =
      info[0].As<Napi::External<SherpaOnnxOnlineRecognizer>>().Data();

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

  {
    // Reject a synchronous decode that would overlap a pending
    // decodeAsync, including a stream driven through a second recognizer.
    std::lock_guard<std::mutex> lock(g_online_decode_mutex);
    for (const SherpaOnnxOnlineStream *s : streams) {
      if (g_online_stream_busy.count(s) != 0) {
        Napi::Error::New(env,
                         "One of the streams has a pending decodeAsync "
                         "call. Await it before calling decodeStreams.")
            .ThrowAsJavaScriptException();
        return;
      }
    }
    if (!g_online_decode_busy.insert(recognizer).second) {
      Napi::Error::New(env,
                       "Another decode is already in flight for this "
                       "recognizer. Await it before calling decodeStreams "
                       "again.")
          .ThrowAsJavaScriptException();
      return;
    }
  }

  SherpaOnnxDecodeMultipleOnlineStreams(recognizer, streams.data(),
                                        static_cast<int32_t>(streams.size()));

  {
    std::lock_guard<std::mutex> lock(g_online_decode_mutex);
    g_online_decode_busy.erase(recognizer);
  }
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

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env,
                         "Argument 0 should be an online recognizer pointer.")
        .ThrowAsJavaScriptException();

    return {};
  }

  if (!info[1].IsExternal()) {
    Napi::TypeError::New(env, "Argument 1 should be an online stream pointer.")
        .ThrowAsJavaScriptException();

    return {};
  }

  const SherpaOnnxOnlineRecognizer *recognizer =
      info[0].As<Napi::External<SherpaOnnxOnlineRecognizer>>().Data();

  const SherpaOnnxOnlineStream *stream =
      info[1].As<Napi::External<SherpaOnnxOnlineStream>>().Data();

  if (!CheckStreamNotBusy(env, stream)) {
    return {};
  }

  const char *json = SherpaOnnxGetOnlineStreamResultAsJson(recognizer, stream);
  Napi::String s = Napi::String::New(env, json);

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

  if (!CheckStreamNotBusy(env, stream)) {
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

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env,
                         "Argument 0 should be an online recognizer pointer.")
        .ThrowAsJavaScriptException();

    return;
  }

  if (!info[1].IsExternal()) {
    Napi::TypeError::New(env, "Argument 1 should be an online stream pointer.")
        .ThrowAsJavaScriptException();

    return;
  }

  const SherpaOnnxOnlineRecognizer *recognizer =
      info[0].As<Napi::External<SherpaOnnxOnlineRecognizer>>().Data();

  const SherpaOnnxOnlineStream *stream =
      info[1].As<Napi::External<SherpaOnnxOnlineStream>>().Data();

  if (!CheckStreamNotBusy(env, stream)) {
    return;
  }

  SherpaOnnxOnlineStreamReset(recognizer, stream);
}

static Napi::Boolean IsEndpointWrapper(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() != 2) {
    std::ostringstream os;
    os << "Expect only 2 arguments. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return {};
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env,
                         "Argument 0 should be an online recognizer pointer.")
        .ThrowAsJavaScriptException();

    return {};
  }

  if (!info[1].IsExternal()) {
    Napi::TypeError::New(env, "Argument 1 should be an online stream pointer.")
        .ThrowAsJavaScriptException();

    return {};
  }

  const SherpaOnnxOnlineRecognizer *recognizer =
      info[0].As<Napi::External<SherpaOnnxOnlineRecognizer>>().Data();

  const SherpaOnnxOnlineStream *stream =
      info[1].As<Napi::External<SherpaOnnxOnlineStream>>().Data();

  int32_t is_endpoint = SherpaOnnxOnlineStreamIsEndpoint(recognizer, stream);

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
