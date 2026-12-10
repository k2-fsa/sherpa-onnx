// scripts/node-addon-api/src/non-streaming-tts.cc
//
// Copyright (c)  2024  Xiaomi Corporation

#include <algorithm>
#include <atomic>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "macros.h"  // NOLINT
#include "napi.h"    // NOLINT
#include "sherpa-onnx/c-api/c-api.h"
#include "typed-array.h"  // NOLINT

#define SHERPA_ONNX_ASSIGN_TTS_ATTR()                                  \
  do {                                                                 \
    SHERPA_ONNX_ASSIGN_ATTR_STR(rule_fsts, ruleFsts);                  \
    SHERPA_ONNX_ASSIGN_ATTR_INT32(max_num_sentences, maxNumSentences); \
    SHERPA_ONNX_ASSIGN_ATTR_STR(rule_fars, ruleFars);                  \
    SHERPA_ONNX_ASSIGN_ATTR_FLOAT(silence_scale, silenceScale);        \
  } while (0)

#define SHERPA_ONNX_DELETE_TTS_C_STR()                          \
  do {                                                          \
    SHERPA_ONNX_DELETE_C_STR(c.model.vits.model);               \
    SHERPA_ONNX_DELETE_C_STR(c.model.vits.lexicon);             \
    SHERPA_ONNX_DELETE_C_STR(c.model.vits.tokens);              \
    SHERPA_ONNX_DELETE_C_STR(c.model.vits.data_dir);            \
                                                                \
    SHERPA_ONNX_DELETE_C_STR(c.model.matcha.acoustic_model);    \
    SHERPA_ONNX_DELETE_C_STR(c.model.matcha.vocoder);           \
    SHERPA_ONNX_DELETE_C_STR(c.model.matcha.lexicon);           \
    SHERPA_ONNX_DELETE_C_STR(c.model.matcha.tokens);            \
    SHERPA_ONNX_DELETE_C_STR(c.model.matcha.data_dir);          \
                                                                \
    SHERPA_ONNX_DELETE_C_STR(c.model.kitten.model);             \
    SHERPA_ONNX_DELETE_C_STR(c.model.kitten.voices);            \
    SHERPA_ONNX_DELETE_C_STR(c.model.kitten.tokens);            \
    SHERPA_ONNX_DELETE_C_STR(c.model.kitten.data_dir);          \
    SHERPA_ONNX_DELETE_C_STR(c.model.kitten.lexicon);           \
                                                                 \
    SHERPA_ONNX_DELETE_C_STR(c.model.zipvoice.tokens);          \
    SHERPA_ONNX_DELETE_C_STR(c.model.zipvoice.encoder);         \
    SHERPA_ONNX_DELETE_C_STR(c.model.zipvoice.decoder);         \
    SHERPA_ONNX_DELETE_C_STR(c.model.zipvoice.vocoder);         \
    SHERPA_ONNX_DELETE_C_STR(c.model.zipvoice.data_dir);        \
    SHERPA_ONNX_DELETE_C_STR(c.model.zipvoice.lexicon);         \
                                                                 \
    SHERPA_ONNX_DELETE_C_STR(c.model.kokoro.model);             \
    SHERPA_ONNX_DELETE_C_STR(c.model.kokoro.voices);            \
    SHERPA_ONNX_DELETE_C_STR(c.model.kokoro.tokens);            \
    SHERPA_ONNX_DELETE_C_STR(c.model.kokoro.data_dir);          \
    SHERPA_ONNX_DELETE_C_STR(c.model.kokoro.lexicon);           \
    SHERPA_ONNX_DELETE_C_STR(c.model.kokoro.lang);              \
                                                                \
    SHERPA_ONNX_DELETE_C_STR(c.model.pocket.lm_flow);           \
    SHERPA_ONNX_DELETE_C_STR(c.model.pocket.lm_main);           \
    SHERPA_ONNX_DELETE_C_STR(c.model.pocket.encoder);           \
    SHERPA_ONNX_DELETE_C_STR(c.model.pocket.decoder);           \
    SHERPA_ONNX_DELETE_C_STR(c.model.pocket.text_conditioner);  \
    SHERPA_ONNX_DELETE_C_STR(c.model.pocket.vocab_json);        \
    SHERPA_ONNX_DELETE_C_STR(c.model.pocket.token_scores_json); \
                                                                \
    SHERPA_ONNX_DELETE_C_STR(c.model.supertonic.duration_predictor);  \
    SHERPA_ONNX_DELETE_C_STR(c.model.supertonic.text_encoder);        \
    SHERPA_ONNX_DELETE_C_STR(c.model.supertonic.vector_estimator);    \
    SHERPA_ONNX_DELETE_C_STR(c.model.supertonic.vocoder);             \
    SHERPA_ONNX_DELETE_C_STR(c.model.supertonic.tts_json);            \
    SHERPA_ONNX_DELETE_C_STR(c.model.supertonic.unicode_indexer);     \
    SHERPA_ONNX_DELETE_C_STR(c.model.supertonic.voice_style);         \
                                                                \
    SHERPA_ONNX_DELETE_C_STR(c.model.provider);                 \
                                                                \
    SHERPA_ONNX_DELETE_C_STR(c.rule_fsts);                      \
    SHERPA_ONNX_DELETE_C_STR(c.rule_fars);                      \
  } while (0)

#define SHERPA_ONNX_DELETE_GENERATION_C_STR(c)                  \
  do {                                                          \
    SHERPA_ONNX_DELETE_C_STR(c.reference_text);                 \
    SHERPA_ONNX_DELETE_C_STR(c.extra);                          \
    if (c.reference_audio) {                                    \
      delete[] c.reference_audio;                               \
    }                                                           \
    if (c.phoneme_codepoints) {                                 \
      delete[] c.phoneme_codepoints;                            \
    }                                                           \
    if (c.phoneme_codepoints_lens) {                            \
      delete[] c.phoneme_codepoints_lens;                       \
    }                                                           \
    if (c.tokens) {                                             \
      /* c.tokens is a FLAT array of sum(tokens_lens) strings,   \
         not one per sentence, so free every token. */           \
      int32_t num_tokens = 0;                                   \
      if (c.tokens_lens) {                                      \
        for (int32_t i = 0; i != c.tokens_num_sentences; ++i) { \
          num_tokens += c.tokens_lens[i];                       \
        }                                                       \
      }                                                         \
      for (int32_t i = 0; i != num_tokens; ++i) {               \
        SHERPA_ONNX_DELETE_C_STR(c.tokens[i]);                  \
      }                                                         \
      delete[] c.tokens;                                        \
    }                                                           \
    if (c.tokens_lens) {                                        \
      delete[] c.tokens_lens;                                   \
    }                                                           \
  } while (0)

static std::string JsObjectToJson(Napi::Env env, const Napi::Object &obj) {
  Napi::Object json = env.Global().Get("JSON").As<Napi::Object>();
  Napi::Function stringify = json.Get("stringify").As<Napi::Function>();
  return stringify.Call(json, {obj}).As<Napi::String>().Utf8Value();
}

static SherpaOnnxGenerationConfig GetGenerationConfig(Napi::Object o) {
  SherpaOnnxGenerationConfig c;
  memset(&c, 0, sizeof(c));

  Napi::Env env = o.Env();

  // Validate before marshalling anything: phonemeCodepoints must be an array
  // of arrays of numbers and tokens an array of arrays of strings. Anything
  // else is a caller bug, so throw a JS exception and bail out.
  struct {
    const char *name;
    const char *element_type;
    bool numeric;
  } nested_arrays[] = {
      {"phonemeCodepoints", "number", true},
      {"tokens", "string", false},
  };
  for (const auto &f : nested_arrays) {
    if (!o.Has(f.name)) {
      continue;
    }
    Napi::Value v = o.Get(f.name);
    // An optional field that was declared but left unset arrives here as
    // undefined/null. Treat that as "not provided" instead of a type error,
    // matching how referenceAudio is handled below.
    if (v.IsUndefined() || v.IsNull()) {
      continue;
    }
    if (!v.IsArray()) {
      Napi::TypeError::New(env, std::string(f.name) + " must be an array of arrays")
          .ThrowAsJavaScriptException();
      return c;
    }
    Napi::Array outer = v.As<Napi::Array>();
    for (uint32_t i = 0; i < outer.Length(); ++i) {
      Napi::Value e = outer.Get(i);
      if (!e.IsArray()) {
        Napi::TypeError::New(
            env,
            std::string(f.name) + "[" + std::to_string(i) + "] must be an array")
            .ThrowAsJavaScriptException();
        return c;
      }
      Napi::Array inner = e.As<Napi::Array>();
      if (inner.Length() == 0) {
        // The C API requires every sentence to have at least one entry.
        Napi::TypeError::New(
            env,
            std::string(f.name) + "[" + std::to_string(i) +
                "] must be a non-empty array")
            .ThrowAsJavaScriptException();
        return c;
      }
      for (uint32_t j = 0; j < inner.Length(); ++j) {
        Napi::Value item = inner.Get(j);
        bool ok = f.numeric ? item.IsNumber() : item.IsString();
        if (!ok) {
          Napi::TypeError::New(
              env,
              std::string(f.name) + "[" + std::to_string(i) + "][" +
                  std::to_string(j) + "] must be a " + f.element_type)
              .ThrowAsJavaScriptException();
          return c;
        }
      }
    }
  }

  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(silence_scale, silenceScale);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(speed, speed);
  SHERPA_ONNX_ASSIGN_ATTR_INT32(sid, sid);
  SHERPA_ONNX_ASSIGN_ATTR_INT32(num_steps, numSteps);
  SHERPA_ONNX_ASSIGN_ATTR_STR(reference_text, referenceText);
  SHERPA_ONNX_ASSIGN_ATTR_INT32(reference_sample_rate, referenceSampleRate);

  if (o.Has("referenceAudio") && o.Get("referenceAudio").IsTypedArray()) {
    auto arr = o.Get("referenceAudio").As<Napi::Float32Array>();
    int32_t n = GetFloat32ArrayElementLength(arr);

    if (n > 0) {
      float *buf = new float[n];
      std::copy(arr.Data(), arr.Data() + n, buf);

      c.reference_audio = buf;
      c.reference_audio_len = n;
    }
  }

  if (o.Has("extra") && o.Get("extra").IsObject()) {
    std::string s = JsObjectToJson(o.Env(), o.Get("extra").As<Napi::Object>());

    char *p = new char[s.size() + 1];
    std::copy(s.begin(), s.end(), p);
    p[s.size()] = '\0';

    c.extra = p;
  }

  // phonemeCodepoints: JS number[][] -> one flat int32 array plus the
  // per-sentence lengths, as expected by the C API.
  if (o.Has("phonemeCodepoints") && o.Get("phonemeCodepoints").IsArray()) {
    Napi::Array outer = o.Get("phonemeCodepoints").As<Napi::Array>();
    uint32_t n = outer.Length();

    if (n > 0) {
      std::vector<int32_t> flat;
      int32_t *lens = new int32_t[n];

      for (uint32_t i = 0; i < n; ++i) {
        Napi::Array inner = outer.Get(i).As<Napi::Array>();
        uint32_t m = inner.Length();
        lens[i] = static_cast<int32_t>(m);
        for (uint32_t j = 0; j < m; ++j) {
          flat.push_back(inner.Get(j).ToNumber().Int32Value());
        }
      }

      int32_t *buf = new int32_t[flat.empty() ? 1 : flat.size()];
      std::copy(flat.begin(), flat.end(), buf);

      c.phoneme_codepoints = buf;
      c.phoneme_codepoints_lens = lens;
      c.phoneme_codepoints_num_sentences = static_cast<int32_t>(n);
    }
  }

  // tokens: JS string[][] -> one flat char** array plus the per-sentence
  // lengths, as expected by the C API.
  if (o.Has("tokens") && o.Get("tokens").IsArray()) {
    Napi::Array outer = o.Get("tokens").As<Napi::Array>();
    uint32_t n = outer.Length();

    if (n > 0) {
      std::vector<const char *> flat;
      int32_t *lens = new int32_t[n];

      for (uint32_t i = 0; i < n; ++i) {
        Napi::Array inner = outer.Get(i).As<Napi::Array>();
        uint32_t m = inner.Length();
        lens[i] = static_cast<int32_t>(m);
        for (uint32_t j = 0; j < m; ++j) {
          std::string s = inner.Get(j).ToString().Utf8Value();
          char *q = new char[s.size() + 1];
          std::copy(s.begin(), s.end(), q);
          q[s.size()] = 0;
          flat.push_back(q);
        }
      }

      const char **buf = new const char *[flat.empty() ? 1 : flat.size()];
      std::copy(flat.begin(), flat.end(), buf);

      c.tokens = buf;
      c.tokens_lens = lens;
      c.tokens_num_sentences = static_cast<int32_t>(n);
    }
  }

  return c;
}

static SherpaOnnxOfflineTtsVitsModelConfig GetOfflineTtsVitsModelConfig(
    Napi::Object obj) {
  SherpaOnnxOfflineTtsVitsModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("vits") || !obj.Get("vits").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("vits").As<Napi::Object>();
  SHERPA_ONNX_ASSIGN_ATTR_STR(model, model);
  SHERPA_ONNX_ASSIGN_ATTR_STR(lexicon, lexicon);
  SHERPA_ONNX_ASSIGN_ATTR_STR(tokens, tokens);
  // data_dir is deprecated and ignored since v2.0.0 (espeak-ng is gone). Kept
  // only so the C struct slot stays valid; the same applies to the matcha,
  // kokoro, kitten and zipvoice model configs below.
  SHERPA_ONNX_ASSIGN_ATTR_STR(data_dir, dataDir);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(noise_scale, noiseScale);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(noise_scale_w, noiseScaleW);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(length_scale, lengthScale);

  return c;
}

static SherpaOnnxOfflineTtsMatchaModelConfig GetOfflineTtsMatchaModelConfig(
    Napi::Object obj) {
  SherpaOnnxOfflineTtsMatchaModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("matcha") || !obj.Get("matcha").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("matcha").As<Napi::Object>();
  SHERPA_ONNX_ASSIGN_ATTR_STR(acoustic_model, acousticModel);
  SHERPA_ONNX_ASSIGN_ATTR_STR(vocoder, vocoder);
  SHERPA_ONNX_ASSIGN_ATTR_STR(lexicon, lexicon);
  SHERPA_ONNX_ASSIGN_ATTR_STR(tokens, tokens);
  SHERPA_ONNX_ASSIGN_ATTR_STR(data_dir, dataDir);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(noise_scale, noiseScale);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(length_scale, lengthScale);

  return c;
}

static SherpaOnnxOfflineTtsKokoroModelConfig GetOfflineTtsKokoroModelConfig(
    Napi::Object obj) {
  SherpaOnnxOfflineTtsKokoroModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("kokoro") || !obj.Get("kokoro").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("kokoro").As<Napi::Object>();
  SHERPA_ONNX_ASSIGN_ATTR_STR(model, model);
  SHERPA_ONNX_ASSIGN_ATTR_STR(voices, voices);
  SHERPA_ONNX_ASSIGN_ATTR_STR(tokens, tokens);
  SHERPA_ONNX_ASSIGN_ATTR_STR(data_dir, dataDir);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(length_scale, lengthScale);
  SHERPA_ONNX_ASSIGN_ATTR_STR(lexicon, lexicon);
  SHERPA_ONNX_ASSIGN_ATTR_STR(lang, lang);

  return c;
}

static SherpaOnnxOfflineTtsKittenModelConfig GetOfflineTtsKittenModelConfig(
    Napi::Object obj) {
  SherpaOnnxOfflineTtsKittenModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("kitten") || !obj.Get("kitten").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("kitten").As<Napi::Object>();
  SHERPA_ONNX_ASSIGN_ATTR_STR(model, model);
  SHERPA_ONNX_ASSIGN_ATTR_STR(voices, voices);
  SHERPA_ONNX_ASSIGN_ATTR_STR(tokens, tokens);
  SHERPA_ONNX_ASSIGN_ATTR_STR(data_dir, dataDir);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(length_scale, lengthScale);
  SHERPA_ONNX_ASSIGN_ATTR_STR(lexicon, lexicon);

  return c;
}

static SherpaOnnxOfflineTtsZipvoiceModelConfig
GetOfflineTtsZipvoiceModelConfig(Napi::Object obj) {
  SherpaOnnxOfflineTtsZipvoiceModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("zipvoice") || !obj.Get("zipvoice").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("zipvoice").As<Napi::Object>();
  SHERPA_ONNX_ASSIGN_ATTR_STR(tokens, tokens);
  SHERPA_ONNX_ASSIGN_ATTR_STR(encoder, encoder);
  SHERPA_ONNX_ASSIGN_ATTR_STR(decoder, decoder);
  SHERPA_ONNX_ASSIGN_ATTR_STR(vocoder, vocoder);
  SHERPA_ONNX_ASSIGN_ATTR_STR(data_dir, dataDir);
  SHERPA_ONNX_ASSIGN_ATTR_STR(lexicon, lexicon);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(feat_scale, featScale);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(t_shift, tShift);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(target_rms, targetRms);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(guidance_scale, guidanceScale);

  return c;
}

static SherpaOnnxOfflineTtsPocketModelConfig GetOfflineTtsPocketModelConfig(
    Napi::Object obj) {
  SherpaOnnxOfflineTtsPocketModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("pocket") || !obj.Get("pocket").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("pocket").As<Napi::Object>();

  SHERPA_ONNX_ASSIGN_ATTR_STR(lm_flow, lmFlow);
  SHERPA_ONNX_ASSIGN_ATTR_STR(lm_main, lmMain);
  SHERPA_ONNX_ASSIGN_ATTR_STR(encoder, encoder);
  SHERPA_ONNX_ASSIGN_ATTR_STR(decoder, decoder);
  SHERPA_ONNX_ASSIGN_ATTR_STR(text_conditioner, textConditioner);
  SHERPA_ONNX_ASSIGN_ATTR_STR(vocab_json, vocabJson);
  SHERPA_ONNX_ASSIGN_ATTR_STR(token_scores_json, tokenScoresJson);

  if (o.Has("voiceEmbeddingCacheCapacity")) {
    c.voice_embedding_cache_capacity =
        o.Get("voiceEmbeddingCacheCapacity").As<Napi::Number>().Int32Value();
  } else {
    c.voice_embedding_cache_capacity = 50;
  }

  return c;
}

static SherpaOnnxOfflineTtsSupertonicModelConfig
GetOfflineTtsSupertonicModelConfig(Napi::Object obj) {
  SherpaOnnxOfflineTtsSupertonicModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("supertonic") || !obj.Get("supertonic").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("supertonic").As<Napi::Object>();

  SHERPA_ONNX_ASSIGN_ATTR_STR(duration_predictor, durationPredictor);
  SHERPA_ONNX_ASSIGN_ATTR_STR(text_encoder, textEncoder);
  SHERPA_ONNX_ASSIGN_ATTR_STR(vector_estimator, vectorEstimator);
  SHERPA_ONNX_ASSIGN_ATTR_STR(vocoder, vocoder);
  SHERPA_ONNX_ASSIGN_ATTR_STR(tts_json, ttsJson);
  SHERPA_ONNX_ASSIGN_ATTR_STR(unicode_indexer, unicodeIndexer);
  SHERPA_ONNX_ASSIGN_ATTR_STR(voice_style, voiceStyle);

  return c;
}

static SherpaOnnxOfflineTtsModelConfig GetOfflineTtsModelConfig(
    Napi::Object obj) {
  SherpaOnnxOfflineTtsModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("model") || !obj.Get("model").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("model").As<Napi::Object>();

  c.vits = GetOfflineTtsVitsModelConfig(o);
  c.matcha = GetOfflineTtsMatchaModelConfig(o);
  c.kokoro = GetOfflineTtsKokoroModelConfig(o);
  c.kitten = GetOfflineTtsKittenModelConfig(o);
  c.zipvoice = GetOfflineTtsZipvoiceModelConfig(o);
  c.pocket = GetOfflineTtsPocketModelConfig(o);
  c.supertonic = GetOfflineTtsSupertonicModelConfig(o);

  SHERPA_ONNX_ASSIGN_ATTR_INT32(num_threads, numThreads);

  SHERPA_ONNX_ASSIGN_ATTR_BOOL(debug, debug);

  SHERPA_ONNX_ASSIGN_ATTR_STR(provider, provider);

  return c;
}

// Async worker for creating OfflineTts
class CreateOfflineTtsAsyncWorker : public Napi::AsyncWorker {
 public:
  CreateOfflineTtsAsyncWorker(Napi::Env env,
                              const SherpaOnnxOfflineTtsConfig &config,
                              const std::string &error_message)
      : Napi::AsyncWorker(env),
        config_(config),
        deferred_(Napi::Promise::Deferred::New(env)),
        error_message_(error_message) {}

  Napi::Promise Promise() { return deferred_.Promise(); }

 protected:
  void Execute() override {
    // Create OfflineTts
    tts_ = SherpaOnnxCreateOfflineTts(&config_);
    if (!tts_) {
      SetError(error_message_);
    }
  }

  void OnOK() override {
    Napi::Env env = Env();
    deferred_.Resolve(Napi::External<SherpaOnnxOfflineTts>::New(
        env, const_cast<SherpaOnnxOfflineTts *>(tts_),
        [](Napi::Env, SherpaOnnxOfflineTts *ptr) {
          SherpaOnnxDestroyOfflineTts(ptr);
        }));
  }

  void OnError(const Napi::Error &e) override { deferred_.Reject(e.Value()); }

  ~CreateOfflineTtsAsyncWorker() override {
    SherpaOnnxOfflineTtsConfig &c = config_;

    SHERPA_ONNX_DELETE_TTS_C_STR();
  }

 private:
  SherpaOnnxOfflineTtsConfig config_;
  const SherpaOnnxOfflineTts *tts_ = nullptr;
  Napi::Promise::Deferred deferred_;
  std::string error_message_;
};

// JS wrapper
static Napi::Value CreateOfflineTtsAsyncWrapper(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();

  if (info.Length() != 1 || !info[0].IsObject()) {
    Napi::TypeError::New(env, "Expect 1 object argument for config")
        .ThrowAsJavaScriptException();
    return env.Null();
  }

  const std::string error_message =
      ConfigErrorMessage(info[0], "Failed to create offline TTS.");

  Napi::Object o = info[0].As<Napi::Object>();

  SherpaOnnxOfflineTtsConfig c;
  memset(&c, 0, sizeof(c));

  c.model = GetOfflineTtsModelConfig(o);
  SHERPA_ONNX_ASSIGN_TTS_ATTR();

  auto *worker = new CreateOfflineTtsAsyncWorker(env, c, error_message);
  worker->Queue();
  return worker->Promise();
}

static Napi::External<SherpaOnnxOfflineTts> CreateOfflineTtsWrapper(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
#if __OHOS__
  // the last argument is the NativeResourceManager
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

  SherpaOnnxOfflineTtsConfig c;
  memset(&c, 0, sizeof(c));

  c.model = GetOfflineTtsModelConfig(o);

  SHERPA_ONNX_ASSIGN_TTS_ATTR();

#if __OHOS__
  const SherpaOnnxOfflineTts *tts = nullptr;

  if (use_resource_manager) {
    std::unique_ptr<NativeResourceManager,
                    decltype(&OH_ResourceManager_ReleaseNativeResourceManager)>
        mgr(OH_ResourceManager_InitNativeResourceManager(env, info[1]),
            &OH_ResourceManager_ReleaseNativeResourceManager);
    tts = SherpaOnnxCreateOfflineTtsOHOS(&c, mgr.get());
  } else {
    tts = SherpaOnnxCreateOfflineTts(&c);
  }
#else
  const SherpaOnnxOfflineTts *tts = SherpaOnnxCreateOfflineTts(&c);
#endif

  SHERPA_ONNX_DELETE_TTS_C_STR();

  if (!tts) {
    Napi::TypeError::New(
        env, ConfigErrorMessage(info[0], "Failed to create offline TTS."))
        .ThrowAsJavaScriptException();

    return {};
  }

  return Napi::External<SherpaOnnxOfflineTts>::New(
      env, const_cast<SherpaOnnxOfflineTts *>(tts),
      [](Napi::Env env, SherpaOnnxOfflineTts *tts) {
        SherpaOnnxDestroyOfflineTts(tts);
      });
}

static Napi::Number OfflineTtsSampleRateWrapper(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();

  if (info.Length() != 1) {
    std::ostringstream os;
    os << "Expect only 1 argument. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return {};
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env, "Argument 0 should be an offline tts pointer.")
        .ThrowAsJavaScriptException();

    return {};
  }

  const SherpaOnnxOfflineTts *tts =
      info[0].As<Napi::External<SherpaOnnxOfflineTts>>().Data();

  int32_t sample_rate = SherpaOnnxOfflineTtsSampleRate(tts);

  return Napi::Number::New(env, sample_rate);
}

static Napi::Number OfflineTtsNumSpeakersWrapper(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();

  if (info.Length() != 1) {
    std::ostringstream os;
    os << "Expect only 1 argument. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return {};
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env, "Argument 0 should be an offline tts pointer.")
        .ThrowAsJavaScriptException();

    return {};
  }

  const SherpaOnnxOfflineTts *tts =
      info[0].As<Napi::External<SherpaOnnxOfflineTts>>().Data();

  int32_t num_speakers = SherpaOnnxOfflineTtsNumSpeakers(tts);

  return Napi::Number::New(env, num_speakers);
}

static Napi::String OfflineTtsLangWrapper(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();

  if (info.Length() != 1) {
    std::ostringstream os;
    os << "Expect only 1 argument. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return {};
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env, "Argument 0 should be an offline tts pointer.")
        .ThrowAsJavaScriptException();

    return {};
  }

  const SherpaOnnxOfflineTts *tts =
      info[0].As<Napi::External<SherpaOnnxOfflineTts>>().Data();

  const char *s = SherpaOnnxOfflineTtsLang(tts);
  std::string lang = s;
  SherpaOnnxDestroyOfflineTtsLang(s);

  return Napi::String::New(env, lang);
}

// synchronous version
static Napi::Object OfflineTtsGenerateWithConfigWrapper(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();

  if (info.Length() != 2) {
    Napi::TypeError::New(env, "Expect 2 arguments")
        .ThrowAsJavaScriptException();
    return {};
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env, "Argument 0 must be OfflineTts handle")
        .ThrowAsJavaScriptException();
    return {};
  }

  if (!info[1].IsObject()) {
    Napi::TypeError::New(env, "Argument 1 must be an object")
        .ThrowAsJavaScriptException();
    return {};
  }

  const SherpaOnnxOfflineTts *tts =
      info[0].As<Napi::External<SherpaOnnxOfflineTts>>().Data();

  Napi::Object obj = info[1].As<Napi::Object>();

  if (!obj.Has("text") || !obj.Get("text").IsString()) {
    Napi::TypeError::New(env, "obj.text must be a string")
        .ThrowAsJavaScriptException();
    return {};
  }

  std::string text = obj.Get("text").As<Napi::String>().Utf8Value();

  bool enable_external_buffer = true;
  if (obj.Has("enableExternalBuffer") &&
      obj.Get("enableExternalBuffer").IsBoolean()) {
    enable_external_buffer =
        obj.Get("enableExternalBuffer").As<Napi::Boolean>().Value();
  }

  Napi::Object genObj =
      obj.Has("generationConfig") && obj.Get("generationConfig").IsObject()
          ? obj.Get("generationConfig").As<Napi::Object>()
          : Napi::Object::New(env);

  SherpaOnnxGenerationConfig gen_config = GetGenerationConfig(genObj);
  if (env.IsExceptionPending()) {
    // GetGenerationConfig throws before allocating anything, so there is
    // nothing to free here.
    return {};
  }

  const SherpaOnnxGeneratedAudio *audio =
      SherpaOnnxOfflineTtsGenerateWithConfig(tts, text.c_str(), &gen_config,
                                             nullptr, nullptr);

  SHERPA_ONNX_DELETE_GENERATION_C_STR(gen_config);

  if (!audio) {
    // Generation failed. The C API already logged the reason (for instance
    // phonemeCodepoints and tokens are mutually exclusive). Return empty
    // audio instead of throwing, matching C++/C/Python/Rust/Go/Java.
    Napi::Object result = Napi::Object::New(env);
    result.Set("samples", Napi::Float32Array::New(env, 0));
    result.Set("sampleRate", 0);
    return result;
  }

  Napi::Object result = Napi::Object::New(env);
  int32_t sample_rate = audio->sample_rate;

  if (enable_external_buffer) {
    Napi::ArrayBuffer buffer = Napi::ArrayBuffer::New(
        env, const_cast<float *>(audio->samples), sizeof(float) * audio->n,
        [](Napi::Env, void *, const SherpaOnnxGeneratedAudio *hint) {
          SherpaOnnxDestroyOfflineTtsGeneratedAudio(hint);
        },
        audio);

    result.Set("samples", Napi::Float32Array::New(env, audio->n, buffer, 0));
  } else {
    Napi::ArrayBuffer buffer =
        Napi::ArrayBuffer::New(env, sizeof(float) * audio->n);

    auto arr = Napi::Float32Array::New(env, audio->n, buffer, 0);

    std::copy(audio->samples, audio->samples + audio->n, arr.Data());

    SherpaOnnxDestroyOfflineTtsGeneratedAudio(audio);

    result.Set("samples", arr);
  }

  result.Set("sampleRate", sample_rate);
  return result;
}

static Napi::Object OfflineTtsGenerateWrapper(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();

  if (info.Length() != 2) {
    std::ostringstream os;
    os << "Expect only 2 arguments. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return {};
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env, "Argument 0 should be an offline tts pointer.")
        .ThrowAsJavaScriptException();

    return {};
  }

  const SherpaOnnxOfflineTts *tts =
      info[0].As<Napi::External<SherpaOnnxOfflineTts>>().Data();

  if (!info[1].IsObject()) {
    Napi::TypeError::New(env, "Argument 1 should be an object")
        .ThrowAsJavaScriptException();

    return {};
  }

  Napi::Object obj = info[1].As<Napi::Object>();

  if (!obj.Has("text")) {
    Napi::TypeError::New(env, "The argument object should have a field text")
        .ThrowAsJavaScriptException();

    return {};
  }

  if (!obj.Get("text").IsString()) {
    Napi::TypeError::New(env, "The object['text'] should be a string")
        .ThrowAsJavaScriptException();

    return {};
  }

  if (!obj.Has("sid")) {
    Napi::TypeError::New(env, "The argument object should have a field sid")
        .ThrowAsJavaScriptException();

    return {};
  }

  if (!obj.Get("sid").IsNumber()) {
    Napi::TypeError::New(env, "The object['sid'] should be a number")
        .ThrowAsJavaScriptException();

    return {};
  }

  if (!obj.Has("speed")) {
    Napi::TypeError::New(env, "The argument object should have a field speed")
        .ThrowAsJavaScriptException();

    return {};
  }

  if (!obj.Get("speed").IsNumber()) {
    Napi::TypeError::New(env, "The object['speed'] should be a number")
        .ThrowAsJavaScriptException();

    return {};
  }

  bool enable_external_buffer = true;
  if (obj.Has("enableExternalBuffer") &&
      obj.Get("enableExternalBuffer").IsBoolean()) {
    enable_external_buffer =
        obj.Get("enableExternalBuffer").As<Napi::Boolean>().Value();
  }

  Napi::String _text = obj.Get("text").As<Napi::String>();
  std::string text = _text.Utf8Value();
  int32_t sid = obj.Get("sid").As<Napi::Number>().Int32Value();
  float speed = obj.Get("speed").As<Napi::Number>().FloatValue();

  const SherpaOnnxGeneratedAudio *audio;
  SherpaOnnxGenerationConfig gen_config;
  memset(&gen_config, 0, sizeof(gen_config));
  gen_config.sid = sid;
  gen_config.speed = speed;
  audio = SherpaOnnxOfflineTtsGenerateWithConfig(tts, text.c_str(), &gen_config,
                                                 nullptr, nullptr);

  if (enable_external_buffer) {
    Napi::ArrayBuffer arrayBuffer = Napi::ArrayBuffer::New(
        env, const_cast<float *>(audio->samples), sizeof(float) * audio->n,
        [](Napi::Env /*env*/, void * /*data*/,
           const SherpaOnnxGeneratedAudio *hint) {
          SherpaOnnxDestroyOfflineTtsGeneratedAudio(hint);
        },
        audio);
    Napi::Float32Array float32Array =
        Napi::Float32Array::New(env, audio->n, arrayBuffer, 0);

    Napi::Object ans = Napi::Object::New(env);
    ans.Set(Napi::String::New(env, "samples"), float32Array);
    ans.Set(Napi::String::New(env, "sampleRate"), audio->sample_rate);
    return ans;
  } else {
    // don't use external buffer
    Napi::ArrayBuffer arrayBuffer =
        Napi::ArrayBuffer::New(env, sizeof(float) * audio->n);

    Napi::Float32Array float32Array =
        Napi::Float32Array::New(env, audio->n, arrayBuffer, 0);

    std::copy(audio->samples, audio->samples + audio->n, float32Array.Data());

    Napi::Object ans = Napi::Object::New(env);
    ans.Set(Napi::String::New(env, "samples"), float32Array);
    ans.Set(Napi::String::New(env, "sampleRate"), audio->sample_rate);
    SherpaOnnxDestroyOfflineTtsGeneratedAudio(audio);
    return ans;
  }
}

// Cancellation (JS callback returning 0/false) is best-effort: the producer
// checks the flag before synthesizing the next chunk and already-queued
// chunks are suppressed before reaching JS, but audio synthesized before the
// flag was observed is not rolled back from the final result.
struct TtsCallbackData {
  std::vector<float> samples;
  float progress;
  std::shared_ptr<std::atomic<bool>> cancelled;
  // FIFO drain marker queued by the producer after the last real chunk; it is
  // processed on the main thread with a valid env (unlike the TSFN finalizer,
  // which may run during environment teardown where JS must not execute)
  bool done_sentinel = false;
};

// Settlement state shared between the AsyncWorker (generation_done) and the
// FIFO done-sentinel processed by InvokeJsCallback (callbacks_drained). Both
// signals fire on the main thread with a valid env, so plain fields need no
// synchronization and no JS runs from the TSFN finalizer (unsafe during
// environment teardown). The promise settles only when the SECOND signal
// arrives, guaranteeing every queued progress callback ran — and any error it
// recorded is visible — before resolve/reject.
struct TtsSettleState {
  explicit TtsSettleState(Napi::Env env) : deferred(env) {}
  Napi::Promise::Deferred deferred;
  bool generation_done = false;
  bool callbacks_drained = false;
  bool settled = false;
  bool use_external_buffer = false;
  const SherpaOnnxGeneratedAudio *audio = nullptr;
  std::string error;
};

static void SettleIfReady(Napi::Env env,
                          const std::shared_ptr<TtsSettleState> &state) {
  if (state->settled || !state->generation_done || !state->callbacks_drained) {
    return;
  }

  if (!state->error.empty()) {
    if (state->audio) {
      SherpaOnnxDestroyOfflineTtsGeneratedAudio(state->audio);
      state->audio = nullptr;
    }
    state->deferred.Reject(Napi::Error::New(env, state->error).Value());
    state->settled = true;
    return;
  }

  if (state->audio == nullptr) {
    state->deferred.Reject(
        Napi::Error::New(env, "TTS generation produced no audio").Value());
    state->settled = true;
    return;
  }

  Napi::Object ans = Napi::Object::New(env);
  if (state->use_external_buffer) {
    const SherpaOnnxGeneratedAudio *audio = state->audio;
    Napi::ArrayBuffer arrayBuffer = Napi::ArrayBuffer::New(
        env, const_cast<float *>(audio->samples), sizeof(float) * audio->n,
        [](Napi::Env /*env*/, void * /*data*/,
           const SherpaOnnxGeneratedAudio *hint) {
          SherpaOnnxDestroyOfflineTtsGeneratedAudio(hint);
        },
        audio);
    // The ArrayBuffer finalizer owns the audio from here on
    state->audio = nullptr;
    Napi::Float32Array float32Array =
        Napi::Float32Array::New(env, audio->n, arrayBuffer, 0);

    ans.Set(Napi::String::New(env, "samples"), float32Array);
    ans.Set(Napi::String::New(env, "sampleRate"), audio->sample_rate);
  } else {
    Napi::ArrayBuffer arrayBuffer =
        Napi::ArrayBuffer::New(env, sizeof(float) * state->audio->n);

    Napi::Float32Array float32Array =
        Napi::Float32Array::New(env, state->audio->n, arrayBuffer, 0);

    std::copy(state->audio->samples, state->audio->samples + state->audio->n,
              float32Array.Data());

    ans.Set(Napi::String::New(env, "samples"), float32Array);
    ans.Set(Napi::String::New(env, "sampleRate"), state->audio->sample_rate);
    SherpaOnnxDestroyOfflineTtsGeneratedAudio(state->audio);
    state->audio = nullptr;
  }

  state->deferred.Resolve(ans);
  state->settled = true;
}

// Settlement must never fail silently: if building the result or settling
// throws, free the audio and reject so the promise cannot stay pending.
static void SettleOrFail(Napi::Env env,
                         const std::shared_ptr<TtsSettleState> &state) {
  try {
    SettleIfReady(env, state);
  } catch (...) {
    if (state->audio) {
      SherpaOnnxDestroyOfflineTtsGeneratedAudio(state->audio);
      state->audio = nullptr;
    }
    if (!state->settled) {
      try {
        state->deferred.Reject(
            Napi::Error::New(env, "TTS settlement failed").Value());
        state->settled = true;
      } catch (...) {
      }
    }
  }
}

// Context owned by the TSFN: the JS receiver plus the settlement state, so
// the FIFO done-sentinel processed in InvokeJsCallback can deliver the
// second settle signal (the finalizer only destroys the context).
struct TtsTsfnContext {
  TtsTsfnContext(Napi::Env env, Napi::Value self)
      : self(Napi::Persistent(self)),
        state(std::make_shared<TtsSettleState>(env)) {}
  Napi::Reference<Napi::Value> self;
  std::shared_ptr<TtsSettleState> state;
};

// see
// https://github.com/nodejs/node-addon-examples/blob/main/src/6-threadsafe-function/typed_threadsafe_function/node-addon-api/clock.cc
//
// Ownership contract: each TtsCallbackData is heap-allocated by the producer
// (TTS worker thread) and freed exactly once here, on the main thread, after
// the JS callback runs. N-API guarantees every queued item is delivered to
// this function (with env == nullptr during teardown), so no other cleanup
// path may touch these pointers.
static void InvokeJsCallback(Napi::Env env, Napi::Function callback,
                             TtsTsfnContext *context, TtsCallbackData *data) {
  // RAII so the chunk is freed exactly once even if the JS callback throws
  std::unique_ptr<TtsCallbackData> owned(data);

  if (data->done_sentinel) {
    // Queue is FIFO, so every real chunk was already delivered. During
    // environment teardown (env == nullptr) only the sentinel is freed.
    if (env != nullptr && context != nullptr) {
      context->state->callbacks_drained = true;
      SettleOrFail(env, context->state);
    }
    return;
  }

  if (env == nullptr || callback == nullptr ||
      (data->cancelled && data->cancelled->load())) {
    return;
  }

  Napi::ArrayBuffer arrayBuffer =
      Napi::ArrayBuffer::New(env, sizeof(float) * data->samples.size());

  Napi::Float32Array float32Array =
      Napi::Float32Array::New(env, data->samples.size(), arrayBuffer, 0);

  std::copy(data->samples.begin(), data->samples.end(), float32Array.Data());

  Napi::Object arg = Napi::Object::New(env);
  arg.Set(Napi::String::New(env, "samples"), float32Array);
  arg.Set(Napi::String::New(env, "progress"), data->progress);

  // A JS exception must not unwind through the N-API callback boundary nor be
  // left pending on the env (either corrupts later native calls). A throwing
  // callback cancels the generation and records the error; the settle path
  // waits for the queue to drain, so the rejection is deterministic. Both
  // node-addon-api exception modes are covered.
  bool cancel_requested = false;
  std::string error_message;
  try {
    auto v = callback.Call(context->self.Value(), {arg});

    if (env.IsExceptionPending()) {
      Napi::Error e = env.GetAndClearPendingException();
      error_message = e.Message();
      cancel_requested = true;
    } else if ((v.IsBoolean() && !v.As<Napi::Boolean>().Value()) ||
               (v.IsNumber() && v.As<Napi::Number>().Int32Value() == 0)) {
      cancel_requested = true;
    }
  } catch (const Napi::Error &e) {
    error_message = e.Message();
    cancel_requested = true;
  } catch (...) {
    error_message = "onProgress callback threw";
    cancel_requested = true;
  }

  if (cancel_requested && data->cancelled) {
    data->cancelled->store(true);
  }
  if (!error_message.empty() && context->state->error.empty()) {
    context->state->error = "onProgress callback threw: " + error_message;
  }
}

using TSFN = Napi::TypedThreadSafeFunction<TtsTsfnContext, TtsCallbackData,
                                           InvokeJsCallback>;

// Chunks, not bytes: each entry is one progress callback's samples. The
// producer runs on a worker thread, so a full queue blocks synthesis (never
// the event loop) — backpressure instead of unbounded sample copies. 16
// chunks of ~1s audio is comfortably above any real consumer lag.
constexpr size_t kMaxPendingTtsChunks = 16;

class TtsGenerateWorker : public Napi::AsyncWorker {
 public:
  TtsGenerateWorker(const Napi::Env &env, TSFN tsfn,
                    std::shared_ptr<TtsSettleState> state,
                    const SherpaOnnxOfflineTts *tts, const std::string &text,
                    float speed, int32_t sid, bool use_external_buffer)
      : tsfn_(tsfn),
        Napi::AsyncWorker{env, "TtsGenerateWorker"},
        state_(std::move(state)),
        tts_(tts),
        text_(text),
        speed_(speed),
        sid_(sid),
        use_external_buffer_(use_external_buffer) {}

  Napi::Promise Promise() { return state_->deferred.Promise(); }

  ~TtsGenerateWorker() = default;

 protected:
  void Execute() override {
    auto callback = [](const float *samples, int32_t n, float progress,
                       void *arg) -> int32_t {
      TtsGenerateWorker *_this = reinterpret_cast<TtsGenerateWorker *>(arg);

      if (_this->cancelled_->load()) {
#if __OHOS__
        OH_LOG_INFO(LOG_APP, "TtsGenerate is cancelled");
#endif
        return 0;
      }

      auto data = new TtsCallbackData;
      data->samples = std::vector<float>{samples, samples + n};
      data->progress = progress;
      data->cancelled = _this->cancelled_;

      const auto status = _this->tsfn_.BlockingCall(data);
      if (status != napi_ok) {
        delete data;
        if (status == napi_closing) {
          _this->tsfn_closing_ = true;
        }
        return 0;
      }

      return 1;
    };
    SherpaOnnxGenerationConfig gen_config;
    memset(&gen_config, 0, sizeof(gen_config));
    gen_config.sid = sid_;
    gen_config.speed = speed_;
    audio_ = SherpaOnnxOfflineTtsGenerateWithConfig(
        tts_, text_.c_str(), &gen_config, callback, this);

    if (!tsfn_closing_) {
      auto *done = new TtsCallbackData;
      done->done_sentinel = true;
      const auto status = tsfn_.BlockingCall(done);
      if (status != napi_ok) {
        delete done;
        if (status == napi_closing) {
          tsfn_closing_ = true;
        } else {
          sentinel_failed_ = true;
        }
      }
    }
    if (!tsfn_closing_) {
      tsfn_.Release();
    }
  }

  void OnOK() override {
    state_->generation_done = true;
    state_->audio = audio_;
    state_->use_external_buffer = use_external_buffer_;
    if (sentinel_failed_ || tsfn_closing_) {
      // No drain signal will ever arrive; fail the generation instead of
      // leaving the promise pending forever
      if (state_->error.empty()) {
        state_->error = "TTS progress queue failed";
      }
      state_->callbacks_drained = true;
    }
    SettleOrFail(Env(), state_);
  }

 private:
  TSFN tsfn_;
  std::shared_ptr<TtsSettleState> state_;
  const SherpaOnnxOfflineTts *tts_;
  std::string text_;
  float speed_;
  int32_t sid_;
  bool use_external_buffer_;

  const SherpaOnnxGeneratedAudio *audio_;

  std::shared_ptr<std::atomic<bool>> cancelled_ =
      std::make_shared<std::atomic<bool>>(false);
  // Worker-thread only: set when BlockingCall observes napi_closing, after
  // which the TSFN must not be touched again (not even Release)
  bool tsfn_closing_ = false;
  // Worker-thread write in Execute, main-thread read in OnOK (sequenced by
  // AsyncWorker): the done-sentinel could not be queued, so OnOK must not
  // wait for a drain signal that will never arrive
  bool sentinel_failed_ = false;
};

static Napi::Object OfflineTtsGenerateAsyncWrapper(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();

  if (info.Length() != 2) {
    std::ostringstream os;
    os << "Expect only 2 arguments. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return {};
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env, "Argument 0 should be an offline tts pointer.")
        .ThrowAsJavaScriptException();

    return {};
  }

  const SherpaOnnxOfflineTts *tts =
      info[0].As<Napi::External<SherpaOnnxOfflineTts>>().Data();

  if (!info[1].IsObject()) {
    Napi::TypeError::New(env, "Argument 1 should be an object")
        .ThrowAsJavaScriptException();

    return {};
  }

  Napi::Object obj = info[1].As<Napi::Object>();

  if (!obj.Has("text")) {
    Napi::TypeError::New(env, "The argument object should have a field text")
        .ThrowAsJavaScriptException();

    return {};
  }

  if (!obj.Get("text").IsString()) {
    Napi::TypeError::New(env, "The object['text'] should be a string")
        .ThrowAsJavaScriptException();

    return {};
  }

  if (!obj.Has("sid")) {
    Napi::TypeError::New(env, "The argument object should have a field sid")
        .ThrowAsJavaScriptException();

    return {};
  }

  if (!obj.Get("sid").IsNumber()) {
    Napi::TypeError::New(env, "The object['sid'] should be a number")
        .ThrowAsJavaScriptException();

    return {};
  }

  if (!obj.Has("speed")) {
    Napi::TypeError::New(env, "The argument object should have a field speed")
        .ThrowAsJavaScriptException();

    return {};
  }

  if (!obj.Get("speed").IsNumber()) {
    Napi::TypeError::New(env, "The object['speed'] should be a number")
        .ThrowAsJavaScriptException();

    return {};
  }

  bool enable_external_buffer = true;
  if (obj.Has("enableExternalBuffer") &&
      obj.Get("enableExternalBuffer").IsBoolean()) {
    enable_external_buffer =
        obj.Get("enableExternalBuffer").As<Napi::Boolean>().Value();
  }

  Napi::String _text = obj.Get("text").As<Napi::String>();
  std::string text = _text.Utf8Value();
  int32_t sid = obj.Get("sid").As<Napi::Number>().Int32Value();
  float speed = obj.Get("speed").As<Napi::Number>().FloatValue();

  Napi::Function cb;
  if (obj.Has("callback") && obj.Get("callback").IsFunction()) {
    cb = obj.Get("callback").As<Napi::Function>();
  }

  auto context = new TtsTsfnContext(env, info.This());

  TSFN tsfn = TSFN::New(
      env,
      cb,                 // JavaScript function called asynchronously
      "TtsGenerateFunc",  // Name
      kMaxPendingTtsChunks,
      1,                  // Only one thread will use this initially
      context,
      [](Napi::Env, void *, TtsTsfnContext *ctx) { delete ctx; });

  TtsGenerateWorker *worker = new TtsGenerateWorker(
      env, tsfn, context->state, tts, text, speed, sid,
      enable_external_buffer);
  worker->Queue();
  return worker->Promise();
}

// Async worker for TTS generation with generationConfig
class TtsGenerateWithConfigWorker : public Napi::AsyncWorker {
 public:
  TtsGenerateWithConfigWorker(const Napi::Env &env, TSFN tsfn,
                              std::shared_ptr<TtsSettleState> state,
                              const SherpaOnnxOfflineTts *tts,
                              const std::string &text,
                              const SherpaOnnxGenerationConfig &gen_config,
                              bool use_external_buffer)
      : tsfn_(tsfn),
        Napi::AsyncWorker(env, "TtsGenerateWithConfigWorker"),
        state_(std::move(state)),
        tts_(tts),
        text_(text),
        gen_config_(gen_config),
        use_external_buffer_(use_external_buffer) {}

  Napi::Promise Promise() { return state_->deferred.Promise(); }

  ~TtsGenerateWithConfigWorker() {
    SHERPA_ONNX_DELETE_GENERATION_C_STR(gen_config_);
  }

 protected:
  void Execute() override {
    auto callback = [](const float *samples, int32_t n, float progress,
                       void *arg) -> int32_t {
      TtsGenerateWithConfigWorker *_this =
          reinterpret_cast<TtsGenerateWithConfigWorker *>(arg);

      if (_this->cancelled_->load()) {
        return 0;
      }

      auto data = new TtsCallbackData;
      data->samples = std::vector<float>{samples, samples + n};
      data->progress = progress;
      data->cancelled = _this->cancelled_;

      const auto status = _this->tsfn_.BlockingCall(data);
      if (status != napi_ok) {
        delete data;
        if (status == napi_closing) {
          _this->tsfn_closing_ = true;
        }
        return 0;
      }

      return 1;
    };

    audio_ = SherpaOnnxOfflineTtsGenerateWithConfig(
        tts_, text_.c_str(), &gen_config_, callback, this);

    if (!tsfn_closing_) {
      auto *done = new TtsCallbackData;
      done->done_sentinel = true;
      const auto status = tsfn_.BlockingCall(done);
      if (status != napi_ok) {
        delete done;
        if (status == napi_closing) {
          tsfn_closing_ = true;
        } else {
          sentinel_failed_ = true;
        }
      }
    }
    if (!tsfn_closing_) {
      tsfn_.Release();
    }
  }

  void OnOK() override {
    state_->generation_done = true;
    state_->audio = audio_;
    state_->use_external_buffer = use_external_buffer_;
    if (sentinel_failed_ || tsfn_closing_) {
      // No drain signal will ever arrive; fail the generation instead of
      // leaving the promise pending forever
      if (state_->error.empty()) {
        state_->error = "TTS progress queue failed";
      }
      state_->callbacks_drained = true;
    }
    SettleOrFail(Env(), state_);
  }

 private:
  TSFN tsfn_;
  std::shared_ptr<TtsSettleState> state_;
  const SherpaOnnxOfflineTts *tts_;
  std::string text_;
  SherpaOnnxGenerationConfig gen_config_;
  bool use_external_buffer_;
  const SherpaOnnxGeneratedAudio *audio_;
  std::shared_ptr<std::atomic<bool>> cancelled_ =
      std::make_shared<std::atomic<bool>>(false);
  bool tsfn_closing_ = false;
  bool sentinel_failed_ = false;
};

static Napi::Object OfflineTtsGenerateAsyncWithConfigWrapper(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();

  if (info.Length() != 2 || !info[0].IsExternal() || !info[1].IsObject()) {
    Napi::TypeError::New(env, "Expect (External<OfflineTts>, Object)")
        .ThrowAsJavaScriptException();
    return {};
  }

  const SherpaOnnxOfflineTts *tts =
      info[0].As<Napi::External<SherpaOnnxOfflineTts>>().Data();
  Napi::Object obj = info[1].As<Napi::Object>();

  if (!obj.Has("text") || !obj.Get("text").IsString()) {
    Napi::TypeError::New(env, "obj.text must be a string")
        .ThrowAsJavaScriptException();
    return {};
  }

  std::string text = obj.Get("text").As<Napi::String>().Utf8Value();

  bool enable_external_buffer = true;
  if (obj.Has("enableExternalBuffer") &&
      obj.Get("enableExternalBuffer").IsBoolean()) {
    enable_external_buffer =
        obj.Get("enableExternalBuffer").As<Napi::Boolean>().Value();
  }

  Napi::Function cb;
  if (obj.Has("callback") && obj.Get("callback").IsFunction()) {
    cb = obj.Get("callback").As<Napi::Function>();
  }

  // Parse and validate the generation config before creating any resources.
  SherpaOnnxGenerationConfig gen_config;
  memset(&gen_config, 0, sizeof(gen_config));
  if (obj.Has("generationConfig") && obj.Get("generationConfig").IsObject()) {
    gen_config =
        GetGenerationConfig(obj.Get("generationConfig").As<Napi::Object>());
    if (env.IsExceptionPending()) {
      return {};
    }
  }

  auto context = new TtsTsfnContext(env, info.This());
  TSFN tsfn = TSFN::New(
      env, cb, "TtsGenerateWithConfig", kMaxPendingTtsChunks, 1, context,
      [](Napi::Env, void *, TtsTsfnContext *ctx) { delete ctx; });

  TtsGenerateWithConfigWorker *worker = new TtsGenerateWithConfigWorker(
      env, tsfn, context->state, tts, text, gen_config,
      enable_external_buffer);
  worker->Queue();
  return worker->Promise();
}

void InitNonStreamingTts(Napi::Env env, Napi::Object exports) {
  exports.Set(Napi::String::New(env, "createOfflineTts"),
              Napi::Function::New(env, CreateOfflineTtsWrapper));

  exports.Set(Napi::String::New(env, "createOfflineTtsAsync"),
              Napi::Function::New(env, CreateOfflineTtsAsyncWrapper));

  exports.Set(Napi::String::New(env, "getOfflineTtsSampleRate"),
              Napi::Function::New(env, OfflineTtsSampleRateWrapper));

  exports.Set(Napi::String::New(env, "getOfflineTtsNumSpeakers"),
              Napi::Function::New(env, OfflineTtsNumSpeakersWrapper));

  exports.Set(Napi::String::New(env, "getOfflineTtsLang"),
              Napi::Function::New(env, OfflineTtsLangWrapper));

  exports.Set(Napi::String::New(env, "offlineTtsGenerate"),
              Napi::Function::New(env, OfflineTtsGenerateWrapper));

  exports.Set(Napi::String::New(env, "offlineTtsGenerateWithConfig"),
              Napi::Function::New(env, OfflineTtsGenerateWithConfigWrapper));

  exports.Set(Napi::String::New(env, "offlineTtsGenerateAsync"),
              Napi::Function::New(env, OfflineTtsGenerateAsyncWrapper));

  exports.Set(
      Napi::String::New(env, "offlineTtsGenerateAsyncWithConfig"),
      Napi::Function::New(env, OfflineTtsGenerateAsyncWithConfigWrapper));
}
