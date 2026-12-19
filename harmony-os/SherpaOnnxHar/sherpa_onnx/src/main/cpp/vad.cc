// scripts/node-addon-api/src/vad.cc
//
// Copyright (c)  2024  Xiaomi Corporation

#include <algorithm>
#include <array>
#include <memory>
#include <sstream>
#include <string>

#include "macros.h"  // NOLINT
#include "napi.h"    // NOLINT
#include "sherpa-onnx/c-api/c-api.h"
#include "typed-array.h"  // NOLINT

static Napi::External<SherpaOnnxCircularBuffer> CreateCircularBufferWrapper(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() != 1) {
    std::ostringstream os;
    os << "Expect only 1 argument. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return {};
  }

  if (!info[0].IsNumber()) {
    Napi::TypeError::New(env, "You should pass an integer as the argument.")
        .ThrowAsJavaScriptException();

    return {};
  }

  const SherpaOnnxCircularBuffer *buf =
      SherpaOnnxCreateCircularBuffer(info[0].As<Napi::Number>().Int32Value());

  return Napi::External<SherpaOnnxCircularBuffer>::New(
      env, const_cast<SherpaOnnxCircularBuffer *>(buf),
      [](Napi::Env env, SherpaOnnxCircularBuffer *p) {
        SherpaOnnxDestroyCircularBuffer(p);
      });
}

static void CircularBufferPushWrapper(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();

  if (info.Length() != 2) {
    std::ostringstream os;
    os << "Expect only 2 arguments. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return;
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env, "Argument 0 should be an CircularBuffer pointer.")
        .ThrowAsJavaScriptException();

    return;
  }

  const SherpaOnnxCircularBuffer *buf =
      info[0].As<Napi::External<SherpaOnnxCircularBuffer>>().Data();

  if (!info[1].IsTypedArray()) {
    Napi::TypeError::New(env, "Argument 1 should be a Float32Array.")
        .ThrowAsJavaScriptException();

    return;
  }

  Napi::Float32Array data = info[1].As<Napi::Float32Array>();

  SherpaOnnxCircularBufferPush(buf, data.Data(),
                               GetFloat32ArrayElementLength(data));
}

// see https://github.com/nodejs/node-addon-api/blob/main/doc/typed_array.md
// https://github.com/nodejs/node-addon-examples/blob/main/src/2-js-to-native-conversion/typed_array_to_native/node-addon-api/typed_array_to_native.cc
static Napi::Float32Array CircularBufferGetWrapper(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();

  if (info.Length() != 3 && info.Length() != 4) {
    std::ostringstream os;
    os << "Expect only 3 or 4 arguments. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return {};
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env, "Argument 0 should be an CircularBuffer pointer.")
        .ThrowAsJavaScriptException();

    return {};
  }

  const SherpaOnnxCircularBuffer *buf =
      info[0].As<Napi::External<SherpaOnnxCircularBuffer>>().Data();

  if (!info[1].IsNumber()) {
    Napi::TypeError::New(env, "Argument 1 should be an integer (startIndex).")
        .ThrowAsJavaScriptException();

    return {};
  }

  if (!info[2].IsNumber()) {
    Napi::TypeError::New(env, "Argument 2 should be an integer (n).")
        .ThrowAsJavaScriptException();

    return {};
  }

  bool enable_external_buffer = true;
  if (info.Length() == 4) {
    if (info[3].IsBoolean()) {
      enable_external_buffer = info[3].As<Napi::Boolean>().Value();
    } else {
      Napi::TypeError::New(env, "Argument 3 should be a boolean.")
          .ThrowAsJavaScriptException();
    }
  }

  int64_t start_index = info[1].As<Napi::Number>().Int64Value();
  int32_t n = info[2].As<Napi::Number>().Int32Value();

  const float *data = SherpaOnnxCircularBufferGet(buf, start_index, n);

  if (enable_external_buffer) {
    Napi::ArrayBuffer arrayBuffer = Napi::ArrayBuffer::New(
        env, const_cast<float *>(data), sizeof(float) * n,
        [](Napi::Env /*env*/, void *p) {
          SherpaOnnxCircularBufferFree(reinterpret_cast<const float *>(p));
        });

    Napi::Float32Array float32Array =
        Napi::Float32Array::New(env, n, arrayBuffer, 0);

    return float32Array;
  } else {
    // don't use external buffer
    Napi::ArrayBuffer arrayBuffer =
        Napi::ArrayBuffer::New(env, sizeof(float) * n);

    Napi::Float32Array float32Array =
        Napi::Float32Array::New(env, n, arrayBuffer, 0);

    std::copy(data, data + n, float32Array.Data());

    SherpaOnnxCircularBufferFree(data);

    return float32Array;
  }
}

static void CircularBufferPopWrapper(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();

  if (info.Length() != 2) {
    std::ostringstream os;
    os << "Expect only 2 arguments. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return;
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env, "Argument 0 should be an CircularBuffer pointer.")
        .ThrowAsJavaScriptException();

    return;
  }

  const SherpaOnnxCircularBuffer *buf =
      info[0].As<Napi::External<SherpaOnnxCircularBuffer>>().Data();

  if (!info[1].IsNumber()) {
    Napi::TypeError::New(env, "Argument 1 should be an integer (n).")
        .ThrowAsJavaScriptException();

    return;
  }

  int32_t n = info[1].As<Napi::Number>().Int32Value();

  SherpaOnnxCircularBufferPop(buf, n);
}

static Napi::Number CircularBufferSizeWrapper(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();

  if (info.Length() != 1) {
    std::ostringstream os;
    os << "Expect only 1 argument. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return {};
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env, "Argument 0 should be an CircularBuffer pointer.")
        .ThrowAsJavaScriptException();

    return {};
  }

  const SherpaOnnxCircularBuffer *buf =
      info[0].As<Napi::External<SherpaOnnxCircularBuffer>>().Data();

  int32_t size = SherpaOnnxCircularBufferSize(buf);

  return Napi::Number::New(env, size);
}

static Napi::Number CircularBufferHeadWrapper(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();

  if (info.Length() != 1) {
    std::ostringstream os;
    os << "Expect only 1 argument. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return {};
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env, "Argument 0 should be an CircularBuffer pointer.")
        .ThrowAsJavaScriptException();

    return {};
  }

  const SherpaOnnxCircularBuffer *buf =
      info[0].As<Napi::External<SherpaOnnxCircularBuffer>>().Data();

  int64_t head = SherpaOnnxCircularBufferHead(buf);

  return Napi::Number::New(env, head);
}

static void CircularBufferResetWrapper(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();

  if (info.Length() != 1) {
    std::ostringstream os;
    os << "Expect only 1 argument. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return;
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env, "Argument 0 should be an CircularBuffer pointer.")
        .ThrowAsJavaScriptException();

    return;
  }

  const SherpaOnnxCircularBuffer *buf =
      info[0].As<Napi::External<SherpaOnnxCircularBuffer>>().Data();

  SherpaOnnxCircularBufferReset(buf);
}

static SherpaOnnxSileroVadModelConfig GetSileroVadConfig(
    const Napi::Object &obj) {
  SherpaOnnxSileroVadModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("sileroVad") || !obj.Get("sileroVad").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("sileroVad").As<Napi::Object>();
  SHERPA_ONNX_ASSIGN_ATTR_STR(model, model);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(threshold, threshold);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(min_silence_duration, minSilenceDuration);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(min_speech_duration, minSpeechDuration);
  SHERPA_ONNX_ASSIGN_ATTR_INT32(window_size, windowSize);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(max_speech_duration, maxSpeechDuration);

  return c;
}

static SherpaOnnxTenVadModelConfig GetTenVadConfig(const Napi::Object &obj) {
  SherpaOnnxTenVadModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("tenVad") || !obj.Get("tenVad").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("tenVad").As<Napi::Object>();
  SHERPA_ONNX_ASSIGN_ATTR_STR(model, model);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(threshold, threshold);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(min_silence_duration, minSilenceDuration);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(min_speech_duration, minSpeechDuration);
  SHERPA_ONNX_ASSIGN_ATTR_INT32(window_size, windowSize);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(max_speech_duration, maxSpeechDuration);

  return c;
}

static SherpaOnnxFireRedVadModelConfig GetFireRedVadConfig(
    const Napi::Object &obj) {
  SherpaOnnxFireRedVadModelConfig c;
  memset(&c, 0, sizeof(c));
  if (!obj.Has("fireRedVad") || !obj.Get("fireRedVad").IsObject()) {
    return c;
  }
  Napi::Object o = obj.Get("fireRedVad").As<Napi::Object>();
  SHERPA_ONNX_ASSIGN_ATTR_STR(model, model);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(threshold, threshold);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(min_silence_duration, minSilenceDuration);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(min_speech_duration, minSpeechDuration);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(max_speech_duration, maxSpeechDuration);
  return c;
}

static bool GetNomoPvadConfig(const Napi::Object &obj,
                              std::array<float, 192> *embedding,
                              SherpaOnnxNomoPvadModelConfig *config) {
  auto value = obj.Get("nomoPvad");
  if (!value.IsObject()) {
    return true;
  }

  auto o = value.As<Napi::Object>();
  auto &c = *config;
  auto samples = o.Get("speakerEmbedding");
  if (!samples.IsUndefined() && !samples.IsNull()) {
    if (!samples.IsTypedArray() ||
        samples.As<Napi::TypedArray>().TypedArrayType() != napi_float32_array) {
      Napi::TypeError::New(obj.Env(), "speakerEmbedding must be a Float32Array")
          .ThrowAsJavaScriptException();
      return false;
    }
    auto data = samples.As<Napi::Float32Array>();
    if (!CheckFloat32ArrayLength(obj.Env(), data, embedding->size(),
                                 "Expected a 192-dimensional embedding")) {
      return false;
    }

    // Keep our own copy while reading the remaining JS properties.
    std::copy_n(data.Data(), embedding->size(), embedding->begin());
    c.speaker_embedding = embedding->data();
    c.speaker_embedding_dim = embedding->size();
  }

  SHERPA_ONNX_ASSIGN_ATTR_STR(model, model);
  SHERPA_ONNX_ASSIGN_ATTR_STR(speaker_embedding_file, speakerEmbeddingFile);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(threshold, threshold);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(min_silence_duration, minSilenceDuration);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(min_speech_duration, minSpeechDuration);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(max_speech_duration, maxSpeechDuration);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(neg_threshold, negThreshold);
  return true;
}

// Stream API wrappers keep the detector and its input stream as separate
// handles, matching the C API and allowing each audio source its own state.
static Napi::External<SherpaOnnxOnlineStream> VadCreateStream(
    const Napi::CallbackInfo &info) {
  auto *vad =
      info[0].As<Napi::External<SherpaOnnxVoiceActivityDetector>>().Data();
  auto *stream = SherpaOnnxVoiceActivityDetectorCreateStream(vad);
  return Napi::External<SherpaOnnxOnlineStream>::New(
      info.Env(), const_cast<SherpaOnnxOnlineStream *>(stream),
      [](Napi::Env, SherpaOnnxOnlineStream *p) {
        SherpaOnnxDestroyOnlineStream(p);
      });
}

static Napi::Number VadSampleRate(const Napi::CallbackInfo &info) {
  auto *vad =
      info[0].As<Napi::External<SherpaOnnxVoiceActivityDetector>>().Data();
  return Napi::Number::New(
      info.Env(), SherpaOnnxVoiceActivityDetectorSampleRate(vad));
}

static Napi::Value VadStreamOp(const Napi::CallbackInfo &info) {
  auto *vad =
      info[0].As<Napi::External<SherpaOnnxVoiceActivityDetector>>().Data();
  auto *stream = info[1].As<Napi::External<SherpaOnnxOnlineStream>>().Data();
  std::string op = info[2].As<Napi::String>().Utf8Value();
  if (op == "ready") {
    return Napi::Boolean::New(
        info.Env(), SherpaOnnxVoiceActivityDetectorIsReady(vad, stream));
  }
  if (op == "empty") {
    return Napi::Boolean::New(info.Env(),
                              SherpaOnnxVoiceActivityDetectorEmptyWithStream(
                                  vad, stream));
  }
  if (op == "detected") {
    return Napi::Boolean::New(info.Env(),
                              SherpaOnnxVoiceActivityDetectorDetectedWithStream(
                                  vad, stream));
  }
  if (op == "process") {
    SherpaOnnxVoiceActivityDetectorProcess(vad, stream);
  } else if (op == "pop") {
    SherpaOnnxVoiceActivityDetectorPopWithStream(vad, stream);
  } else if (op == "clear") {
    SherpaOnnxVoiceActivityDetectorClearWithStream(vad, stream);
  } else if (op == "reset") {
    SherpaOnnxVoiceActivityDetectorResetWithStream(vad, stream);
  } else if (op == "flush") {
    SherpaOnnxVoiceActivityDetectorFlushWithStream(vad, stream);
  }
  if (op == "front" || op == "current") {
    bool enable_external_buffer = true;
    if (info.Length() > 3) {
      if (!info[3].IsBoolean()) {
        Napi::TypeError::New(info.Env(), "Argument 3 should be a boolean.")
            .ThrowAsJavaScriptException();
        return info.Env().Null();
      }
      enable_external_buffer = info[3].As<Napi::Boolean>().Value();
    }

    const SherpaOnnxSpeechSegment *segment = op == "front" ?
        SherpaOnnxVoiceActivityDetectorFrontWithStream(vad, stream) :
        SherpaOnnxVoiceActivityDetectorCurrentSegmentWithStream(vad, stream);
    if (!segment) {
      return info.Env().Null();
    }

    std::unique_ptr<const SherpaOnnxSpeechSegment,
                    decltype(&SherpaOnnxDestroySpeechSegment)>
        segment_owner(segment, SherpaOnnxDestroySpeechSegment);

    // N-API status 22 is napi_no_external_buffers_allowed. Node-addon-api
    // uses the same value for compatibility with Node versions whose headers
    // do not declare this status name.
    constexpr napi_status kNoExternalBuffersAllowed =
        static_cast<napi_status>(22);
    Napi::ArrayBuffer array_buffer;
    bool external_buffer_created = false;
    if (enable_external_buffer) {
      napi_value raw_array_buffer = nullptr;
      const napi_status status = napi_create_external_arraybuffer(
          info.Env(), const_cast<float *>(segment->samples),
          sizeof(float) * segment->n,
          [](napi_env, void *, void *hint) {
            SherpaOnnxDestroySpeechSegment(
                static_cast<const SherpaOnnxSpeechSegment *>(hint));
          },
          const_cast<SherpaOnnxSpeechSegment *>(segment), &raw_array_buffer);

      if (status == napi_ok) {
        array_buffer = Napi::ArrayBuffer(info.Env(), raw_array_buffer);
        segment_owner.release();
        external_buffer_created = true;
      } else if (status != kNoExternalBuffersAllowed) {
        Napi::Error::New(
            info.Env(), "Failed to create external VAD segment buffer")
            .ThrowAsJavaScriptException();
        return info.Env().Null();
      }
    }

    if (!external_buffer_created) {
      array_buffer = Napi::ArrayBuffer::New(
          info.Env(), sizeof(float) * segment->n);
    }

    Napi::Float32Array samples =
        Napi::Float32Array::New(info.Env(), segment->n, array_buffer, 0);
    if (!external_buffer_created) {
      std::copy(segment->samples, segment->samples + segment->n,
                samples.Data());
    }

    auto result = Napi::Object::New(info.Env());
    result.Set("start", segment->start);
    result.Set("samples", samples);
    return result;
  }
  return info.Env().Undefined();
}

static Napi::External<SherpaOnnxVoiceActivityDetector>
CreateVoiceActivityDetectorWrapper(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
#if __OHOS__
  // the last argument is a NativeResourceManager
  if (info.Length() != 1 && info.Length() != 2 && info.Length() != 3) {
    std::ostringstream os;
    os << "Expect 1, 2, or 3 arguments. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return {};
  }
#else
  if (info.Length() != 2) {
    std::ostringstream os;
    os << "Expect only 2 arguments. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return {};
  }
#endif

  if (!info[0].IsObject()) {
    Napi::TypeError::New(env,
                         "You should pass an object as the first argument.")
        .ThrowAsJavaScriptException();

    return {};
  }

  float buffer_size_in_seconds = 60;
  if (info.Length() >= 2 && !info[1].IsUndefined() && !info[1].IsNull()) {
    if (!info[1].IsNumber()) {
      Napi::TypeError::New(env,
                           "You should pass a number as the second argument.")
          .ThrowAsJavaScriptException();

      return {};
    }

    buffer_size_in_seconds = info[1].As<Napi::Number>().FloatValue();
  }

#if __OHOS__
  bool use_resource_manager =
      info.Length() == 3 && !info[2].IsUndefined() && !info[2].IsNull();
  if (use_resource_manager && !info[2].IsObject()) {
    Napi::TypeError::New(
        env, "You should pass a resource manager as the third argument.")
        .ThrowAsJavaScriptException();

    return {};
  }
#endif

  Napi::Object o = info[0].As<Napi::Object>();

  SherpaOnnxVadModelConfig c;
  memset(&c, 0, sizeof(c));
  std::array<float, 192> embedding;
  if (!GetNomoPvadConfig(o, &embedding, &c.nomo_pvad)) {
    return {};
  }

  c.silero_vad = GetSileroVadConfig(o);
  c.ten_vad = GetTenVadConfig(o);
  c.fire_red_vad = GetFireRedVadConfig(o);

  // The C API retains sample_rate for ABI compatibility, but ignores it and
  // derives the actual rate from the selected model.
  SHERPA_ONNX_ASSIGN_ATTR_INT32(num_threads, numThreads);
  SHERPA_ONNX_ASSIGN_ATTR_STR(provider, provider);

  SHERPA_ONNX_ASSIGN_ATTR_BOOL(debug, debug);

#if __OHOS__
  const SherpaOnnxVoiceActivityDetector *vad = nullptr;

  if (use_resource_manager) {
    std::unique_ptr<NativeResourceManager,
                    decltype(&OH_ResourceManager_ReleaseNativeResourceManager)>
        mgr(OH_ResourceManager_InitNativeResourceManager(env, info[2]),
            &OH_ResourceManager_ReleaseNativeResourceManager);

    vad = SherpaOnnxCreateVoiceActivityDetectorOHOS(&c, buffer_size_in_seconds,
                                                    mgr.get());
  } else {
    vad = SherpaOnnxCreateVoiceActivityDetector(&c, buffer_size_in_seconds);
  }
#else
  const SherpaOnnxVoiceActivityDetector *vad =
      SherpaOnnxCreateVoiceActivityDetector(&c, buffer_size_in_seconds);
#endif
  SHERPA_ONNX_DELETE_C_STR(c.silero_vad.model);
  SHERPA_ONNX_DELETE_C_STR(c.ten_vad.model);
  SHERPA_ONNX_DELETE_C_STR(c.fire_red_vad.model);
  SHERPA_ONNX_DELETE_C_STR(c.nomo_pvad.model);
  SHERPA_ONNX_DELETE_C_STR(c.nomo_pvad.speaker_embedding_file);
  SHERPA_ONNX_DELETE_C_STR(c.provider);

  if (!vad) {
    Napi::TypeError::New(
        env, ConfigErrorMessage(info[0], "Failed to create VAD."))
        .ThrowAsJavaScriptException();
    return {};
  }

  return Napi::External<SherpaOnnxVoiceActivityDetector>::New(
      env, const_cast<SherpaOnnxVoiceActivityDetector *>(vad),
      [](Napi::Env env, SherpaOnnxVoiceActivityDetector *p) {
        SherpaOnnxDestroyVoiceActivityDetector(p);
      });
}

// Keep deprecated detector-level exports for compatibility with existing
// JavaScript users. New examples use the stream API above.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
static void VoiceActivityDetectorAcceptWaveformWrapper(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();

  if (info.Length() != 2) {
    std::ostringstream os;
    os << "Expect only 2 arguments. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return;
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env, "Argument 0 should be a VAD pointer.")
        .ThrowAsJavaScriptException();

    return;
  }

  const SherpaOnnxVoiceActivityDetector *vad =
      info[0].As<Napi::External<SherpaOnnxVoiceActivityDetector>>().Data();

  if (!info[1].IsTypedArray()) {
    Napi::TypeError::New(
        env, "Argument 1 should be a Float32Array containing samples")
        .ThrowAsJavaScriptException();

    return;
  }

  Napi::Float32Array samples = info[1].As<Napi::Float32Array>();

  SherpaOnnxVoiceActivityDetectorAcceptWaveform(
      vad, samples.Data(), GetFloat32ArrayElementLength(samples));
}

static Napi::Boolean VoiceActivityDetectorEmptyWrapper(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();

  if (info.Length() != 1) {
    std::ostringstream os;
    os << "Expect only 1 argument. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return {};
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env, "Argument 0 should be a VAD pointer.")
        .ThrowAsJavaScriptException();

    return {};
  }

  const SherpaOnnxVoiceActivityDetector *vad =
      info[0].As<Napi::External<SherpaOnnxVoiceActivityDetector>>().Data();

  int32_t is_empty = SherpaOnnxVoiceActivityDetectorEmpty(vad);

  return Napi::Boolean::New(env, is_empty);
}

static Napi::Boolean VoiceActivityDetectorDetectedWrapper(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();

  if (info.Length() != 1) {
    std::ostringstream os;
    os << "Expect only 1 argument. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return {};
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env, "Argument 0 should be a VAD pointer.")
        .ThrowAsJavaScriptException();

    return {};
  }

  const SherpaOnnxVoiceActivityDetector *vad =
      info[0].As<Napi::External<SherpaOnnxVoiceActivityDetector>>().Data();

  int32_t is_detected = SherpaOnnxVoiceActivityDetectorDetected(vad);

  return Napi::Boolean::New(env, is_detected);
}

static void VoiceActivityDetectorPopWrapper(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();

  if (info.Length() != 1) {
    std::ostringstream os;
    os << "Expect only 1 argument. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return;
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env, "Argument 0 should be a VAD pointer.")
        .ThrowAsJavaScriptException();

    return;
  }

  const SherpaOnnxVoiceActivityDetector *vad =
      info[0].As<Napi::External<SherpaOnnxVoiceActivityDetector>>().Data();

  SherpaOnnxVoiceActivityDetectorPop(vad);
}

static void VoiceActivityDetectorClearWrapper(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();

  if (info.Length() != 1) {
    std::ostringstream os;
    os << "Expect only 1 argument. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return;
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env, "Argument 0 should be a VAD pointer.")
        .ThrowAsJavaScriptException();

    return;
  }

  const SherpaOnnxVoiceActivityDetector *vad =
      info[0].As<Napi::External<SherpaOnnxVoiceActivityDetector>>().Data();

  SherpaOnnxVoiceActivityDetectorClear(vad);
}

static Napi::Object VoiceActivityDetectorFrontWrapper(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();

  if (info.Length() != 1 && info.Length() != 2) {
    std::ostringstream os;
    os << "Expect only 1 or 2 arguments. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return {};
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env, "Argument 0 should be a VAD pointer.")
        .ThrowAsJavaScriptException();

    return {};
  }

  bool enable_external_buffer = true;
  if (info.Length() == 2) {
    if (info[1].IsBoolean()) {
      enable_external_buffer = info[1].As<Napi::Boolean>().Value();
    } else {
      Napi::TypeError::New(env, "Argument 1 should be a boolean.")
          .ThrowAsJavaScriptException();
    }
  }

  const SherpaOnnxVoiceActivityDetector *vad =
      info[0].As<Napi::External<SherpaOnnxVoiceActivityDetector>>().Data();

  const SherpaOnnxSpeechSegment *segment =
      SherpaOnnxVoiceActivityDetectorFront(vad);

  if (enable_external_buffer) {
    Napi::ArrayBuffer arrayBuffer = Napi::ArrayBuffer::New(
        env, const_cast<float *>(segment->samples), sizeof(float) * segment->n,
        [](Napi::Env /*env*/, void * /*data*/,
           const SherpaOnnxSpeechSegment *hint) {
          SherpaOnnxDestroySpeechSegment(hint);
        },
        segment);

    Napi::Float32Array float32Array =
        Napi::Float32Array::New(env, segment->n, arrayBuffer, 0);

    Napi::Object obj = Napi::Object::New(env);
    obj.Set(Napi::String::New(env, "start"),
            Napi::Number::New(env, static_cast<double>(segment->start)));
    obj.Set(Napi::String::New(env, "samples"), float32Array);

    return obj;
  } else {
    Napi::ArrayBuffer arrayBuffer =
        Napi::ArrayBuffer::New(env, sizeof(float) * segment->n);

    Napi::Float32Array float32Array =
        Napi::Float32Array::New(env, segment->n, arrayBuffer, 0);

    std::copy(segment->samples, segment->samples + segment->n,
              float32Array.Data());

    Napi::Object obj = Napi::Object::New(env);
    obj.Set(Napi::String::New(env, "start"),
            Napi::Number::New(env, static_cast<double>(segment->start)));
    obj.Set(Napi::String::New(env, "samples"), float32Array);

    SherpaOnnxDestroySpeechSegment(segment);

    return obj;
  }
}

static void VoiceActivityDetectorResetWrapper(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();

  if (info.Length() != 1) {
    std::ostringstream os;
    os << "Expect only 1 argument. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return;
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env, "Argument 0 should be a VAD pointer.")
        .ThrowAsJavaScriptException();

    return;
  }

  const SherpaOnnxVoiceActivityDetector *vad =
      info[0].As<Napi::External<SherpaOnnxVoiceActivityDetector>>().Data();

  SherpaOnnxVoiceActivityDetectorReset(vad);
}

static void VoiceActivityDetectorFlushWrapper(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();

  if (info.Length() != 1) {
    std::ostringstream os;
    os << "Expect only 1 argument. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return;
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env, "Argument 0 should be a VAD pointer.")
        .ThrowAsJavaScriptException();

    return;
  }

  const SherpaOnnxVoiceActivityDetector *vad =
      info[0].As<Napi::External<SherpaOnnxVoiceActivityDetector>>().Data();

  SherpaOnnxVoiceActivityDetectorFlush(vad);
}
#pragma GCC diagnostic pop

void InitVad(Napi::Env env, Napi::Object exports) {
  exports.Set("voiceActivityDetectorSampleRate",
              Napi::Function::New(env, VadSampleRate));
  exports.Set("voiceActivityDetectorCreateStream",
              Napi::Function::New(env, VadCreateStream));
  exports.Set("voiceActivityDetectorStreamOp",
              Napi::Function::New(env, VadStreamOp));
  exports.Set(Napi::String::New(env, "createCircularBuffer"),
              Napi::Function::New(env, CreateCircularBufferWrapper));

  exports.Set(Napi::String::New(env, "circularBufferPush"),
              Napi::Function::New(env, CircularBufferPushWrapper));

  exports.Set(Napi::String::New(env, "circularBufferGet"),
              Napi::Function::New(env, CircularBufferGetWrapper));

  exports.Set(Napi::String::New(env, "circularBufferPop"),
              Napi::Function::New(env, CircularBufferPopWrapper));

  exports.Set(Napi::String::New(env, "circularBufferSize"),
              Napi::Function::New(env, CircularBufferSizeWrapper));

  exports.Set(Napi::String::New(env, "circularBufferHead"),
              Napi::Function::New(env, CircularBufferHeadWrapper));

  exports.Set(Napi::String::New(env, "circularBufferReset"),
              Napi::Function::New(env, CircularBufferResetWrapper));

  exports.Set(Napi::String::New(env, "createVoiceActivityDetector"),
              Napi::Function::New(env, CreateVoiceActivityDetectorWrapper));

  exports.Set(
      Napi::String::New(env, "voiceActivityDetectorAcceptWaveform"),
      Napi::Function::New(env, VoiceActivityDetectorAcceptWaveformWrapper));

  exports.Set(Napi::String::New(env, "voiceActivityDetectorIsEmpty"),
              Napi::Function::New(env, VoiceActivityDetectorEmptyWrapper));

  exports.Set(Napi::String::New(env, "voiceActivityDetectorIsDetected"),
              Napi::Function::New(env, VoiceActivityDetectorDetectedWrapper));

  exports.Set(Napi::String::New(env, "voiceActivityDetectorPop"),
              Napi::Function::New(env, VoiceActivityDetectorPopWrapper));

  exports.Set(Napi::String::New(env, "voiceActivityDetectorClear"),
              Napi::Function::New(env, VoiceActivityDetectorClearWrapper));

  exports.Set(Napi::String::New(env, "voiceActivityDetectorFront"),
              Napi::Function::New(env, VoiceActivityDetectorFrontWrapper));

  exports.Set(Napi::String::New(env, "voiceActivityDetectorReset"),
              Napi::Function::New(env, VoiceActivityDetectorResetWrapper));

  exports.Set(Napi::String::New(env, "voiceActivityDetectorFlush"),
              Napi::Function::New(env, VoiceActivityDetectorFlushWrapper));
}
