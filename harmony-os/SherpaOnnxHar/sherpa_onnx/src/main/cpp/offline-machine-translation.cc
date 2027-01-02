// scripts/node-addon-api/src/offline-machine-translation.cc
//
// Copyright (c)  2026  Darshith
#include <cstring>
#include <sstream>
#include <string>
#include <utility>

#include "macros.h"  // NOLINT
#include "napi.h"    // NOLINT
#include "sherpa-onnx/c-api/c-api.h"

static SherpaOnnxOfflineMachineTranslationVoxNexusModelConfig
GetOfflineMachineTranslationVoxNexusModelConfig(Napi::Object obj) {
  SherpaOnnxOfflineMachineTranslationVoxNexusModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("voxnexus") || !obj.Get("voxnexus").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("voxnexus").As<Napi::Object>();

  SHERPA_ONNX_ASSIGN_ATTR_STR(encoder, encoder);
  SHERPA_ONNX_ASSIGN_ATTR_STR(decoder, decoder);
  SHERPA_ONNX_ASSIGN_ATTR_STR(tokenizer, tokenizer);

  return c;
}

static SherpaOnnxOfflineMachineTranslationModelConfig
GetOfflineMachineTranslationModelConfig(Napi::Object obj) {
  SherpaOnnxOfflineMachineTranslationModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("model") || !obj.Get("model").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("model").As<Napi::Object>();

  c.voxnexus = GetOfflineMachineTranslationVoxNexusModelConfig(o);

  SHERPA_ONNX_ASSIGN_ATTR_INT32(num_threads, numThreads);
  SHERPA_ONNX_ASSIGN_ATTR_STR(provider, provider);
  SHERPA_ONNX_ASSIGN_ATTR_BOOL(debug, debug);

  return c;
}

static void FreeOfflineMachineTranslationConfig(
    const SherpaOnnxOfflineMachineTranslationConfig &c) {
  SHERPA_ONNX_DELETE_C_STR(c.model.voxnexus.encoder);
  SHERPA_ONNX_DELETE_C_STR(c.model.voxnexus.decoder);
  SHERPA_ONNX_DELETE_C_STR(c.model.voxnexus.tokenizer);
  SHERPA_ONNX_DELETE_C_STR(c.model.provider);
  SHERPA_ONNX_DELETE_C_STR(c.source_language);
  SHERPA_ONNX_DELETE_C_STR(c.target_language);
}

static Napi::External<SherpaOnnxOfflineMachineTranslation>
CreateOfflineMachineTranslationWrapper(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() != 1) {
    std::ostringstream os;
    os << "Expect only 1 argument. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return {};
  }

  if (!info[0].IsObject()) {
    Napi::TypeError::New(env,
                         "You should pass an object as the first argument.")
        .ThrowAsJavaScriptException();

    return {};
  }

  Napi::Object o = info[0].As<Napi::Object>();

  SherpaOnnxOfflineMachineTranslationConfig c;
  memset(&c, 0, sizeof(c));
  c.model = GetOfflineMachineTranslationModelConfig(o);

  SHERPA_ONNX_ASSIGN_ATTR_STR(source_language, sourceLanguage);
  SHERPA_ONNX_ASSIGN_ATTR_STR(target_language, targetLanguage);
  SHERPA_ONNX_ASSIGN_ATTR_INT32(max_source_tokens, maxSourceTokens);
  SHERPA_ONNX_ASSIGN_ATTR_INT32(max_new_tokens, maxNewTokens);
  SHERPA_ONNX_ASSIGN_ATTR_BOOL(split_text, splitText);

  if (o.Has("splitText") && o.Get("splitText").IsBoolean() &&
      !o.Get("splitText").As<Napi::Boolean>().Value()) {
    // In the C API, 0 means "use the default (split)" and a negative value
    // disables splitting. Map JavaScript false to the negative value.
    c.split_text = -1;
  }

  const SherpaOnnxOfflineMachineTranslation *translator =
      SherpaOnnxCreateOfflineMachineTranslation(&c);

  FreeOfflineMachineTranslationConfig(c);

  if (!translator) {
    Napi::TypeError::New(
        env, ConfigErrorMessage(
                 info[0], "Failed to create offline machine translation."))
        .ThrowAsJavaScriptException();

    return {};
  }

  return Napi::External<SherpaOnnxOfflineMachineTranslation>::New(
      env, const_cast<SherpaOnnxOfflineMachineTranslation *>(translator),
      [](Napi::Env env, SherpaOnnxOfflineMachineTranslation *translator) {
        SherpaOnnxDestroyOfflineMachineTranslation(translator);
      });
}

static Napi::External<SherpaOnnxOfflineTextStream>
OfflineMachineTranslationCreateStreamWrapper(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() != 1) {
    std::ostringstream os;
    os << "Expect only 1 argument. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return {};
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env,
                         "You should pass an offline machine translation "
                         "pointer as the first argument")
        .ThrowAsJavaScriptException();

    return {};
  }

  const SherpaOnnxOfflineMachineTranslation *translator =
      info[0].As<Napi::External<SherpaOnnxOfflineMachineTranslation>>().Data();

  SherpaOnnxOfflineTextStream *stream =
      SherpaOnnxOfflineMachineTranslationCreateStream(translator);

  if (!stream) {
    Napi::TypeError::New(env, "Failed to create a text stream.")
        .ThrowAsJavaScriptException();

    return {};
  }

  // The text stream owns only the source text, options and result, so it can
  // be released before or after the translator.
  return Napi::External<SherpaOnnxOfflineTextStream>::New(
      env, stream, [](Napi::Env env, SherpaOnnxOfflineTextStream *stream) {
        SherpaOnnxOfflineMachineTranslationDestroyStream(stream);
      });
}

// Check that info[0] is a text stream and that the next num_strings
// arguments are strings. Throw and return nullptr otherwise.
static const SherpaOnnxOfflineTextStream *GetTextStreamAndCheckStrings(
    const Napi::CallbackInfo &info, size_t num_strings) {
  Napi::Env env = info.Env();
  if (info.Length() != num_strings + 1) {
    std::ostringstream os;
    os << "Expect only " << (num_strings + 1)
       << " argument(s). Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return nullptr;
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(
        env, "You should pass a text stream pointer as the first argument")
        .ThrowAsJavaScriptException();

    return nullptr;
  }

  for (size_t i = 1; i <= num_strings; ++i) {
    if (!info[i].IsString()) {
      std::ostringstream os;
      os << "Argument " << (i + 1) << " should be a string";

      Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

      return nullptr;
    }
  }

  return info[0].As<Napi::External<SherpaOnnxOfflineTextStream>>().Data();
}

// The C API takes NUL-terminated strings, so a string with an embedded NUL
// would be cut short silently. Throw instead and return false.
static bool CheckNoEmbeddedNul(Napi::Env env, const std::string &s,
                               const char *name) {
  if (s.find('\0') == std::string::npos) {
    return true;
  }

  std::ostringstream os;
  os << "The " << name << " must not contain a NUL character";

  Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

  return false;
}

static void OfflineTextStreamSetSourceTextWrapper(
    const Napi::CallbackInfo &info) {
  const SherpaOnnxOfflineTextStream *stream =
      GetTextStreamAndCheckStrings(info, 1);
  if (!stream) {
    return;
  }

  std::string text = info[1].As<Napi::String>().Utf8Value();
  if (!CheckNoEmbeddedNul(info.Env(), text, "source text")) {
    return;
  }

  SherpaOnnxOfflineTextStreamSetSourceText(stream, text.c_str());
}

static void OfflineTextStreamSetOptionWrapper(const Napi::CallbackInfo &info) {
  const SherpaOnnxOfflineTextStream *stream =
      GetTextStreamAndCheckStrings(info, 2);
  if (!stream) {
    return;
  }

  std::string key = info[1].As<Napi::String>().Utf8Value();
  std::string value = info[2].As<Napi::String>().Utf8Value();
  if (!CheckNoEmbeddedNul(info.Env(), key, "option key") ||
      !CheckNoEmbeddedNul(info.Env(), value, "option value")) {
    return;
  }

  SherpaOnnxOfflineTextStreamSetOption(stream, key.c_str(), value.c_str());
}

static Napi::Value OfflineTextStreamHasOptionWrapper(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  const SherpaOnnxOfflineTextStream *stream =
      GetTextStreamAndCheckStrings(info, 1);
  if (!stream) {
    return env.Undefined();
  }

  std::string key = info[1].As<Napi::String>().Utf8Value();
  if (!CheckNoEmbeddedNul(env, key, "option key")) {
    return env.Undefined();
  }

  return Napi::Boolean::New(
      env, SherpaOnnxOfflineTextStreamHasOption(stream, key.c_str()) != 0);
}

static Napi::Value OfflineTextStreamGetOptionWrapper(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  const SherpaOnnxOfflineTextStream *stream =
      GetTextStreamAndCheckStrings(info, 1);
  if (!stream) {
    return env.Undefined();
  }

  std::string key = info[1].As<Napi::String>().Utf8Value();
  if (!CheckNoEmbeddedNul(env, key, "option key")) {
    return env.Undefined();
  }

  const char *value = SherpaOnnxOfflineTextStreamGetOption(stream, key.c_str());
  return Napi::String::New(env, value ? value : "");
}

static Napi::Object ChunkToJs(
    Napi::Env env, const SherpaOnnxOfflineTranslationChunkResult &c) {
  Napi::Object obj = Napi::Object::New(env);

  // Byte offsets and token counts fit easily in a double.
  obj.Set(Napi::String::New(env, "sourceBegin"),
          Napi::Number::New(env, static_cast<double>(c.source_begin)));
  obj.Set(Napi::String::New(env, "sourceEnd"),
          Napi::Number::New(env, static_cast<double>(c.source_end)));
  obj.Set(Napi::String::New(env, "sourceText"),
          Napi::String::New(env, c.source_text ? c.source_text : ""));
  obj.Set(Napi::String::New(env, "text"),
          Napi::String::New(env, c.text ? c.text : ""));

  int32_t n = c.token_ids ? c.num_token_ids : 0;
  Napi::Array token_ids = Napi::Array::New(env, n);
  for (int32_t i = 0; i != n; ++i) {
    token_ids.Set(i,
                  Napi::Number::New(env, static_cast<double>(c.token_ids[i])));
  }
  obj.Set(Napi::String::New(env, "tokenIds"), token_ids);

  obj.Set(Napi::String::New(env, "inputTokens"),
          Napi::Number::New(env, static_cast<double>(c.input_tokens)));
  obj.Set(Napi::String::New(env, "generatedTokens"),
          Napi::Number::New(env, static_cast<double>(c.generated_tokens)));
  obj.Set(Napi::String::New(env, "finishReason"),
          Napi::String::New(env, c.finish_reason ? c.finish_reason : ""));

  return obj;
}

struct TranslationCallbackData {
  Napi::Env env;
  Napi::Function callback;
  // Set when the callback threw. error keeps the thrown value itself, so it
  // can be rethrown unchanged, even when it has no message or is not an Error.
  bool failed = false;
  Napi::Error error;
};

// Runs on the JavaScript thread, inside the synchronous translate call.
// A JS exception must not unwind through the C API or stay pending on the
// env, so it stops translation and the original value is rethrown after the
// call returns.
// Both node-addon-api exception modes are covered.
static int32_t TranslationCallback(
    const SherpaOnnxOfflineTranslationChunkResult *chunk, float progress,
    void *arg) {
  auto data = reinterpret_cast<TranslationCallbackData *>(arg);
  Napi::Env env = data->env;

  try {
    Napi::HandleScope scope(env);
    Napi::Value v = data->callback.Call(
        env.Undefined(),
        {ChunkToJs(env, *chunk), Napi::Number::New(env, progress)});

    if (env.IsExceptionPending()) {
      data->failed = true;
      data->error = env.GetAndClearPendingException();
      return 0;
    }

    // Return false or 0 to stop. Any other value, including undefined,
    // continues translation.
    if ((v.IsBoolean() && !v.As<Napi::Boolean>().Value()) ||
        (v.IsNumber() && v.As<Napi::Number>().DoubleValue() == 0)) {
      return 0;
    }
  } catch (Napi::Error &e) {
    data->failed = true;
    data->error = std::move(e);
    return 0;
  } catch (...) {
    data->failed = true;
    data->error = Napi::Error::New(env, "Translation callback failed");
    return 0;
  }

  return 1;
}

static void OfflineMachineTranslationTranslateStreamWrapper(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() != 2 && info.Length() != 3) {
    std::ostringstream os;
    os << "Expect 2 or 3 arguments. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return;
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env,
                         "You should pass an offline machine translation "
                         "pointer as the first argument")
        .ThrowAsJavaScriptException();

    return;
  }

  if (!info[1].IsExternal()) {
    Napi::TypeError::New(
        env, "You should pass a text stream pointer as the second argument")
        .ThrowAsJavaScriptException();

    return;
  }

  bool has_callback =
      info.Length() == 3 && !info[2].IsUndefined() && !info[2].IsNull();

  if (has_callback && !info[2].IsFunction()) {
    Napi::TypeError::New(env,
                         "The third argument should be a function, undefined "
                         "or null")
        .ThrowAsJavaScriptException();

    return;
  }

  const SherpaOnnxOfflineMachineTranslation *translator =
      info[0].As<Napi::External<SherpaOnnxOfflineMachineTranslation>>().Data();

  const SherpaOnnxOfflineTextStream *stream =
      info[1].As<Napi::External<SherpaOnnxOfflineTextStream>>().Data();

  if (!has_callback) {
    SherpaOnnxOfflineMachineTranslationTranslateStream(translator, stream,
                                                       nullptr, nullptr);
    return;
  }

  TranslationCallbackData data{env, info[2].As<Napi::Function>()};

  SherpaOnnxOfflineMachineTranslationTranslateStream(
      translator, stream, TranslationCallback, &data);

  if (data.failed) {
    data.error.ThrowAsJavaScriptException();
  }
}

static Napi::Value OfflineMachineTranslationGetResultWrapper(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  const SherpaOnnxOfflineTextStream *stream =
      GetTextStreamAndCheckStrings(info, 0);
  if (!stream) {
    return env.Undefined();
  }

  const SherpaOnnxOfflineTranslationResult *r =
      SherpaOnnxOfflineMachineTranslationGetResult(stream);

  if (!r) {
    Napi::Error::New(env, "Failed to get the translation result")
        .ThrowAsJavaScriptException();

    return env.Undefined();
  }

  Napi::Object ans = Napi::Object::New(env);

  ans.Set(Napi::String::New(env, "text"),
          Napi::String::New(env, r->text ? r->text : ""));
  ans.Set(Napi::String::New(env, "sourceLanguage"),
          Napi::String::New(env, r->source_language ? r->source_language : ""));
  ans.Set(Napi::String::New(env, "targetLanguage"),
          Napi::String::New(env, r->target_language ? r->target_language : ""));

  int32_t n = r->chunks ? r->num_chunks : 0;
  Napi::Array chunks = Napi::Array::New(env, n);
  for (int32_t i = 0; i != n; ++i) {
    chunks.Set(i, ChunkToJs(env, r->chunks[i]));
  }
  ans.Set(Napi::String::New(env, "chunks"), chunks);

  ans.Set(Napi::String::New(env, "inputTokens"),
          Napi::Number::New(env, static_cast<double>(r->input_tokens)));
  ans.Set(Napi::String::New(env, "generatedTokens"),
          Napi::Number::New(env, static_cast<double>(r->generated_tokens)));
  ans.Set(Napi::String::New(env, "complete"),
          Napi::Boolean::New(env, r->complete != 0));
  ans.Set(Napi::String::New(env, "cancelled"),
          Napi::Boolean::New(env, r->cancelled != 0));
  ans.Set(Napi::String::New(env, "error"),
          Napi::String::New(env, r->error ? r->error : ""));

  SherpaOnnxOfflineMachineTranslationDestroyResult(r);

  return ans;
}

static Napi::Value OfflineMachineTranslationGetResultAsJsonWrapper(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  const SherpaOnnxOfflineTextStream *stream =
      GetTextStreamAndCheckStrings(info, 0);
  if (!stream) {
    return env.Undefined();
  }

  const char *json = SherpaOnnxOfflineMachineTranslationGetResultAsJson(stream);
  if (!json) {
    return Napi::String::New(env, "");
  }

  Napi::String ans = Napi::String::New(env, json);
  SherpaOnnxOfflineMachineTranslationFreeText(json);
  return ans;
}

void InitOfflineMachineTranslation(Napi::Env env, Napi::Object exports) {
  exports.Set(Napi::String::New(env, "createOfflineMachineTranslation"),
              Napi::Function::New(env, CreateOfflineMachineTranslationWrapper));

  exports.Set(
      Napi::String::New(env, "offlineMachineTranslationCreateStream"),
      Napi::Function::New(env, OfflineMachineTranslationCreateStreamWrapper));

  exports.Set(Napi::String::New(env, "offlineTextStreamSetSourceText"),
              Napi::Function::New(env, OfflineTextStreamSetSourceTextWrapper));

  exports.Set(Napi::String::New(env, "offlineTextStreamSetOption"),
              Napi::Function::New(env, OfflineTextStreamSetOptionWrapper));

  exports.Set(Napi::String::New(env, "offlineTextStreamHasOption"),
              Napi::Function::New(env, OfflineTextStreamHasOptionWrapper));

  exports.Set(Napi::String::New(env, "offlineTextStreamGetOption"),
              Napi::Function::New(env, OfflineTextStreamGetOptionWrapper));

  exports.Set(
      Napi::String::New(env, "offlineMachineTranslationTranslateStream"),
      Napi::Function::New(env,
                          OfflineMachineTranslationTranslateStreamWrapper));

  exports.Set(
      Napi::String::New(env, "offlineMachineTranslationGetResult"),
      Napi::Function::New(env, OfflineMachineTranslationGetResultWrapper));

  exports.Set(
      Napi::String::New(env, "offlineMachineTranslationGetResultAsJson"),
      Napi::Function::New(env,
                          OfflineMachineTranslationGetResultAsJsonWrapper));
}
