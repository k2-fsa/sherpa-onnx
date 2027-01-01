// sherpa-onnx/csrc/voice-activity-detector.cc
//
// Copyright (c)  2024  Xiaomi Corporation
#include "sherpa-onnx/csrc/voice-activity-detector.h"

#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/online-stream.h"
#include "sherpa-onnx/jni/common.h"

// Java and Kotlin carry native handles as long values across the JNI boundary.
template <typename T>
static T *FromHandle(jlong handle) {
  // NOLINTNEXTLINE(performance-no-int-to-ptr)
  return reinterpret_cast<T *>(handle);
}

namespace sherpa_onnx {

static VadModelConfig GetVadModelConfig(JNIEnv *env, jobject config, bool *ok) {
  VadModelConfig ans;

  jclass cls = env->GetObjectClass(config);
  jfieldID fid = nullptr;

  // silero_vad
  fid = env->GetFieldID(cls, "sileroVadModelConfig",
                        "Lcom/k2fsa/sherpa/onnx/SileroVadModelConfig;");
  jobject silero_vad_config = env->GetObjectField(config, fid);
  jclass silero_vad_config_cls = env->GetObjectClass(silero_vad_config);

  SHERPA_ONNX_JNI_READ_STRING(ans.silero_vad.model, model,
                              silero_vad_config_cls, silero_vad_config);

  SHERPA_ONNX_JNI_READ_FLOAT(ans.silero_vad.threshold, threshold,
                             silero_vad_config_cls, silero_vad_config);

  SHERPA_ONNX_JNI_READ_FLOAT(ans.silero_vad.min_silence_duration,
                             minSilenceDuration, silero_vad_config_cls,
                             silero_vad_config);

  SHERPA_ONNX_JNI_READ_FLOAT(ans.silero_vad.min_speech_duration,
                             minSpeechDuration, silero_vad_config_cls,
                             silero_vad_config);

  SHERPA_ONNX_JNI_READ_INT(ans.silero_vad.window_size, windowSize,
                           silero_vad_config_cls, silero_vad_config);

  SHERPA_ONNX_JNI_READ_FLOAT(ans.silero_vad.max_speech_duration,
                             maxSpeechDuration, silero_vad_config_cls,
                             silero_vad_config);

  fid = env->GetFieldID(cls, "tenVadModelConfig",
                        "Lcom/k2fsa/sherpa/onnx/TenVadModelConfig;");
  jobject ten_vad_config = env->GetObjectField(config, fid);
  jclass ten_vad_config_cls = env->GetObjectClass(ten_vad_config);

  SHERPA_ONNX_JNI_READ_STRING(ans.ten_vad.model, model, ten_vad_config_cls,
                              ten_vad_config);

  SHERPA_ONNX_JNI_READ_FLOAT(ans.ten_vad.threshold, threshold,
                             ten_vad_config_cls, ten_vad_config);

  SHERPA_ONNX_JNI_READ_FLOAT(ans.ten_vad.min_silence_duration,
                             minSilenceDuration, ten_vad_config_cls,
                             ten_vad_config);

  SHERPA_ONNX_JNI_READ_FLOAT(ans.ten_vad.min_speech_duration, minSpeechDuration,
                             ten_vad_config_cls, ten_vad_config);

  SHERPA_ONNX_JNI_READ_INT(ans.ten_vad.window_size, windowSize,
                           ten_vad_config_cls, ten_vad_config);

  SHERPA_ONNX_JNI_READ_FLOAT(ans.ten_vad.max_speech_duration, maxSpeechDuration,
                             ten_vad_config_cls, ten_vad_config);

  // fire_red_vad
  fid = env->GetFieldID(cls, "fireRedVadModelConfig",
                        "Lcom/k2fsa/sherpa/onnx/FireRedVadModelConfig;");
  jobject fire_red_vad_config = env->GetObjectField(config, fid);
  jclass fire_red_vad_config_cls = env->GetObjectClass(fire_red_vad_config);

  SHERPA_ONNX_JNI_READ_STRING(ans.fire_red_vad.model, model,
                              fire_red_vad_config_cls, fire_red_vad_config);

  SHERPA_ONNX_JNI_READ_FLOAT(ans.fire_red_vad.threshold, threshold,
                             fire_red_vad_config_cls, fire_red_vad_config);

  SHERPA_ONNX_JNI_READ_FLOAT(ans.fire_red_vad.min_silence_duration,
                             minSilenceDuration, fire_red_vad_config_cls,
                             fire_red_vad_config);

  SHERPA_ONNX_JNI_READ_FLOAT(ans.fire_red_vad.min_speech_duration,
                             minSpeechDuration, fire_red_vad_config_cls,
                             fire_red_vad_config);

  SHERPA_ONNX_JNI_READ_FLOAT(ans.fire_red_vad.max_speech_duration,
                             maxSpeechDuration, fire_red_vad_config_cls,
                             fire_red_vad_config);

  SHERPA_ONNX_JNI_READ_INT(ans.sample_rate, sampleRate, cls, config);

  SHERPA_ONNX_JNI_READ_INT(ans.num_threads, numThreads, cls, config);

  SHERPA_ONNX_JNI_READ_STRING(ans.provider, provider, cls, config);

  SHERPA_ONNX_JNI_READ_BOOL(ans.debug, debug, cls, config);

  *ok = true;
  return ans;
}

}  // namespace sherpa_onnx

SHERPA_ONNX_EXTERN_C
JNIEXPORT jlong JNICALL Java_com_k2fsa_sherpa_onnx_Vad_newFromAsset(
    JNIEnv *env, jobject /*obj*/, jobject asset_manager, jobject _config) {
#if __ANDROID_API__ >= 9
  AAssetManager *mgr = AAssetManager_fromJava(env, asset_manager);
  if (!mgr) {
    SHERPA_ONNX_LOGE("Failed to get asset manager: %p", mgr);
    return 0;
  }
#endif

  bool ok = false;
  auto config = sherpa_onnx::GetVadModelConfig(env, _config, &ok);

  if (!ok) {
    SHERPA_ONNX_LOGE("Please read the error message carefully");
    return 0;
  }

  SHERPA_ONNX_LOGE("config:\n%s", config.ToString().c_str());

#if __ANDROID_API__ >= 9
  if (!config.Validate(mgr)) {
    SHERPA_ONNX_LOGE("Errors found in config!");
    return 0;
  }
#else
  if (!config.Validate()) {
    SHERPA_ONNX_LOGE("Errors found in config!");
    return 0;
  }
#endif

  auto model = new sherpa_onnx::VoiceActivityDetector(
#if __ANDROID_API__ >= 9
      mgr,
#endif
      config);

  return reinterpret_cast<jlong>(model);
}

SHERPA_ONNX_EXTERN_C
JNIEXPORT jlong JNICALL Java_com_k2fsa_sherpa_onnx_Vad_newFromFile(
    JNIEnv *env, jobject /*obj*/, jobject _config) {
  bool ok = false;
  auto config = sherpa_onnx::GetVadModelConfig(env, _config, &ok);

  if (!ok) {
    SHERPA_ONNX_LOGE("Please read the error message carefully");
    return 0;
  }

  SHERPA_ONNX_LOGE("config:\n%s", config.ToString().c_str());

  if (!config.Validate()) {
    SHERPA_ONNX_LOGE("Errors found in config!");
    return 0;
  }

  auto model = new sherpa_onnx::VoiceActivityDetector(config);

  return reinterpret_cast<jlong>(model);
}

SHERPA_ONNX_EXTERN_C
JNIEXPORT void JNICALL Java_com_k2fsa_sherpa_onnx_Vad_delete(JNIEnv * /*env*/,
                                                             jobject /*obj*/,
                                                             jlong ptr) {
  delete FromHandle<sherpa_onnx::VoiceActivityDetector>(ptr);
}

SHERPA_ONNX_EXTERN_C
JNIEXPORT void JNICALL Java_com_k2fsa_sherpa_onnx_Vad_acceptWaveform(
    JNIEnv *env, jobject /*obj*/, jlong ptr, jfloatArray samples) {
  SafeJNI(env, "Vad_acceptWaveform", [&] {
    if (!ValidatePointer(env, ptr, "Vad_acceptWaveform",
                         "VoiceActivityDetector pointer is null.")) {
      return;
    }

    auto model = FromHandle<sherpa_onnx::VoiceActivityDetector>(ptr);
    jfloat *p = env->GetFloatArrayElements(samples, nullptr);
    jsize n = env->GetArrayLength(samples);

    model->AcceptWaveform(p, n);

    env->ReleaseFloatArrayElements(samples, p, JNI_ABORT);
  });
}

SHERPA_ONNX_EXTERN_C
JNIEXPORT jboolean JNICALL Java_com_k2fsa_sherpa_onnx_Vad_empty(
    JNIEnv * /*env*/, jobject /*obj*/, jlong ptr) {
  auto model = FromHandle<sherpa_onnx::VoiceActivityDetector>(ptr);
  return model->Empty();
}

SHERPA_ONNX_EXTERN_C
JNIEXPORT void JNICALL Java_com_k2fsa_sherpa_onnx_Vad_pop(JNIEnv * /*env*/,
                                                          jobject /*obj*/,
                                                          jlong ptr) {
  auto model = FromHandle<sherpa_onnx::VoiceActivityDetector>(ptr);
  model->Pop();
}

SHERPA_ONNX_EXTERN_C
JNIEXPORT void JNICALL Java_com_k2fsa_sherpa_onnx_Vad_clear(JNIEnv * /*env*/,
                                                            jobject /*obj*/,
                                                            jlong ptr) {
  auto model = FromHandle<sherpa_onnx::VoiceActivityDetector>(ptr);
  model->Clear();
}

static jobject ToJavaSpeechSegment(JNIEnv *env,
                                   const sherpa_onnx::SpeechSegment &front) {
  jfloatArray samples_arr =
      env->NewFloatArray(static_cast<jsize>(front.samples.size()));

  if (!samples_arr) {
    SHERPA_ONNX_LOGE("Failed to allocate");
    return nullptr;
  }

  env->SetFloatArrayRegion(samples_arr, 0,
                           static_cast<jsize>(front.samples.size()),
                           front.samples.data());

  jclass cls = env->FindClass("com/k2fsa/sherpa/onnx/SpeechSegment");
  if (!cls) {
    SHERPA_ONNX_LOGE("Failed to find com/k2fsa/sherpa/onnx/SpeechSegment");

    env->DeleteLocalRef(samples_arr);
    return nullptr;
  }

  jmethodID ctor = env->GetMethodID(cls, "<init>", "(J[F)V");
  if (!ctor) {
    SHERPA_ONNX_LOGE("failed to get constructor");

    env->DeleteLocalRef(samples_arr);
    env->DeleteLocalRef(cls);
    return nullptr;
  }

  jobject speechSegment =
      env->NewObject(cls, ctor, static_cast<jlong>(front.start), samples_arr);

  env->DeleteLocalRef(samples_arr);
  env->DeleteLocalRef(cls);

  return speechSegment;
}

SHERPA_ONNX_EXTERN_C
JNIEXPORT jobject JNICALL Java_com_k2fsa_sherpa_onnx_Vad_front(JNIEnv *env,
                                                               jobject /*obj*/,
                                                               jlong ptr) {
  auto vad = FromHandle<sherpa_onnx::VoiceActivityDetector>(ptr);
  if (!vad) {
    return nullptr;
  }

  return ToJavaSpeechSegment(env, vad->Front());
}

SHERPA_ONNX_EXTERN_C
JNIEXPORT jboolean JNICALL Java_com_k2fsa_sherpa_onnx_Vad_isSpeechDetected(
    JNIEnv * /*env*/, jobject /*obj*/, jlong ptr) {
  auto model = FromHandle<sherpa_onnx::VoiceActivityDetector>(ptr);
  return model->IsSpeechDetected();
}

SHERPA_ONNX_EXTERN_C
JNIEXPORT void JNICALL Java_com_k2fsa_sherpa_onnx_Vad_reset(JNIEnv *env,
                                                            jobject /*obj*/,
                                                            jlong ptr) {
  SafeJNI(env, "Vad_reset", [&] {
    if (!ValidatePointer(env, ptr, "Vad_reset",
                         "VoiceActivityDetector pointer is null.")) {
      return;
    }

    auto model = FromHandle<sherpa_onnx::VoiceActivityDetector>(ptr);
    model->Reset();
  });
}

SHERPA_ONNX_EXTERN_C
JNIEXPORT void JNICALL Java_com_k2fsa_sherpa_onnx_Vad_flush(JNIEnv * /*env*/,
                                                            jobject /*obj*/,
                                                            jlong ptr) {
  auto model = FromHandle<sherpa_onnx::VoiceActivityDetector>(ptr);
  model->Flush();
}

SHERPA_ONNX_EXTERN_C
JNIEXPORT jfloat JNICALL Java_com_k2fsa_sherpa_onnx_Vad_compute(
    JNIEnv *env, jobject /*obj*/, jlong ptr, jfloatArray samples) {
  return SafeJNI(
      env, "Vad_compute",
      [&]() -> jfloat {
        if (!ValidatePointer(env, ptr, "Vad_compute",
                             "VoiceActivityDetector pointer is null.")) {
          return -1.0f;
        }
        auto vad = FromHandle<sherpa_onnx::VoiceActivityDetector>(ptr);
        jfloat *p = env->GetFloatArrayElements(samples, nullptr);
        jsize n = env->GetArrayLength(samples);

        float score = vad->Compute(p, n);

        env->ReleaseFloatArrayElements(samples, p, JNI_ABORT);

        return static_cast<jfloat>(score);
      },
      -1.0f);
}

// Keep the no-stream symbols for Kotlin and Java. They already use the
// detector's private VadStreamState, including the state used by Compute().
SHERPA_ONNX_EXTERN_C
JNIEXPORT jint JNICALL Java_com_k2fsa_sherpa_onnx_Vad_sampleRate(
    JNIEnv * /*env*/, jobject /*obj*/, jlong ptr) {
  return FromHandle<sherpa_onnx::VoiceActivityDetector>(ptr)->SampleRate();
}

SHERPA_ONNX_EXTERN_C
JNIEXPORT jlong JNICALL Java_com_k2fsa_sherpa_onnx_Vad_createStream(
    JNIEnv *env, jobject /*obj*/, jlong ptr) {
  return SafeJNI(
      env, "Vad_createStream",
      [&] {
        auto vad = FromHandle<sherpa_onnx::VoiceActivityDetector>(ptr);
        return reinterpret_cast<jlong>(vad->CreateStream().release());
      },
      static_cast<jlong>(0));
}

SHERPA_ONNX_EXTERN_C
JNIEXPORT jboolean JNICALL Java_com_k2fsa_sherpa_onnx_Vad_isReadyWithStream(
    JNIEnv *env, jobject /*obj*/, jlong ptr, jlong stream_ptr) {
  return SafeJNI(
      env, "Vad_isReadyWithStream",
      [&]() -> jboolean {
        auto vad = FromHandle<sherpa_onnx::VoiceActivityDetector>(ptr);
        auto stream = FromHandle<sherpa_onnx::OnlineStream>(stream_ptr);
        return vad->IsReady(stream);
      },
      JNI_FALSE);
}

SHERPA_ONNX_EXTERN_C
JNIEXPORT void JNICALL Java_com_k2fsa_sherpa_onnx_Vad_processWithStream(
    JNIEnv *env, jobject /*obj*/, jlong ptr, jlong stream_ptr) {
  SafeJNI(env, "Vad_processWithStream", [&]() -> void {
    auto vad = FromHandle<sherpa_onnx::VoiceActivityDetector>(ptr);
    auto stream = FromHandle<sherpa_onnx::OnlineStream>(stream_ptr);
    vad->Process(stream);
  });
}

SHERPA_ONNX_EXTERN_C
JNIEXPORT jboolean JNICALL Java_com_k2fsa_sherpa_onnx_Vad_emptyWithStream(
    JNIEnv *env, jobject /*obj*/, jlong ptr, jlong stream_ptr) {
  return SafeJNI(
      env, "Vad_emptyWithStream",
      [&]() -> jboolean {
        auto vad = FromHandle<sherpa_onnx::VoiceActivityDetector>(ptr);
        auto stream = FromHandle<sherpa_onnx::OnlineStream>(stream_ptr);
        return vad->Empty(stream);
      },
      JNI_FALSE);
}

SHERPA_ONNX_EXTERN_C
JNIEXPORT jboolean JNICALL
Java_com_k2fsa_sherpa_onnx_Vad_isSpeechDetectedWithStream(JNIEnv *env,
                                                          jobject /*obj*/,
                                                          jlong ptr,
                                                          jlong stream_ptr) {
  return SafeJNI(
      env, "Vad_isSpeechDetectedWithStream",
      [&]() -> jboolean {
        auto vad = FromHandle<sherpa_onnx::VoiceActivityDetector>(ptr);
        auto stream = FromHandle<sherpa_onnx::OnlineStream>(stream_ptr);
        return vad->IsSpeechDetected(stream);
      },
      JNI_FALSE);
}

SHERPA_ONNX_EXTERN_C
JNIEXPORT jobject JNICALL Java_com_k2fsa_sherpa_onnx_Vad_frontWithStream(
    JNIEnv *env, jobject /*obj*/, jlong ptr, jlong stream_ptr) {
  return SafeJNI(
      env, "Vad_frontWithStream",
      [&]() -> jobject {
        auto vad = FromHandle<sherpa_onnx::VoiceActivityDetector>(ptr);
        auto stream = FromHandle<sherpa_onnx::OnlineStream>(stream_ptr);
        const auto &segment = vad->Front(stream);
        if (segment.start < 0) {
          return nullptr;
        }
        return ToJavaSpeechSegment(env, segment);
      },
      static_cast<jobject>(nullptr));
}

SHERPA_ONNX_EXTERN_C
JNIEXPORT jobject JNICALL
Java_com_k2fsa_sherpa_onnx_Vad_currentSegmentWithStream(JNIEnv *env,
                                                        jobject /*obj*/,
                                                        jlong ptr,
                                                        jlong stream_ptr) {
  return SafeJNI(
      env, "Vad_currentSegmentWithStream",
      [&]() -> jobject {
        auto vad = FromHandle<sherpa_onnx::VoiceActivityDetector>(ptr);
        auto stream = FromHandle<sherpa_onnx::OnlineStream>(stream_ptr);
        const auto &segment = vad->CurrentSpeechSegment(stream);
        if (segment.start < 0) {
          return nullptr;
        }
        return ToJavaSpeechSegment(env, segment);
      },
      static_cast<jobject>(nullptr));
}

SHERPA_ONNX_EXTERN_C
JNIEXPORT void JNICALL Java_com_k2fsa_sherpa_onnx_Vad_popWithStream(
    JNIEnv *env, jobject /*obj*/, jlong ptr, jlong stream_ptr) {
  SafeJNI(env, "Vad_popWithStream", [&]() -> void {
    auto vad = FromHandle<sherpa_onnx::VoiceActivityDetector>(ptr);
    auto stream = FromHandle<sherpa_onnx::OnlineStream>(stream_ptr);
    vad->Pop(stream);
  });
}

SHERPA_ONNX_EXTERN_C
JNIEXPORT void JNICALL Java_com_k2fsa_sherpa_onnx_Vad_clearWithStream(
    JNIEnv *env, jobject /*obj*/, jlong ptr, jlong stream_ptr) {
  SafeJNI(env, "Vad_clearWithStream", [&]() -> void {
    auto vad = FromHandle<sherpa_onnx::VoiceActivityDetector>(ptr);
    auto stream = FromHandle<sherpa_onnx::OnlineStream>(stream_ptr);
    vad->Clear(stream);
  });
}

SHERPA_ONNX_EXTERN_C
JNIEXPORT void JNICALL Java_com_k2fsa_sherpa_onnx_Vad_resetWithStream(
    JNIEnv *env, jobject /*obj*/, jlong ptr, jlong stream_ptr) {
  SafeJNI(env, "Vad_resetWithStream", [&]() -> void {
    auto vad = FromHandle<sherpa_onnx::VoiceActivityDetector>(ptr);
    auto stream = FromHandle<sherpa_onnx::OnlineStream>(stream_ptr);
    vad->Reset(stream);
  });
}

SHERPA_ONNX_EXTERN_C
JNIEXPORT void JNICALL Java_com_k2fsa_sherpa_onnx_Vad_flushWithStream(
    JNIEnv *env, jobject /*obj*/, jlong ptr, jlong stream_ptr) {
  SafeJNI(env, "Vad_flushWithStream", [&]() -> void {
    auto vad = FromHandle<sherpa_onnx::VoiceActivityDetector>(ptr);
    auto stream = FromHandle<sherpa_onnx::OnlineStream>(stream_ptr);
    vad->Flush(stream);
  });
}
