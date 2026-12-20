// sherpa-onnx/jni/offline-machine-translation.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-machine-translation.h"

#include <memory>
#include <string>
#include <utility>

#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/jni/common.h"
#include "sherpa-onnx/jni/offline-text-stream.h"

#if __ANDROID_API__ >= 9
#include "android/asset_manager.h"
#include "android/asset_manager_jni.h"
#endif

namespace sherpa_onnx {

static std::string ReadStringFieldUtf8(JNIEnv *env, jclass cls, jobject obj,
                                       const char *name) {
  jfieldID fid = env->GetFieldID(cls, name, "Ljava/lang/String;");
  if (fid == nullptr) {
    return {};
  }

  jstring value = static_cast<jstring>(env->GetObjectField(obj, fid));
  std::string ans = JStringToUtf8(env, value);
  if (value != nullptr) {
    env->DeleteLocalRef(value);
  }

  return ans;
}

static OfflineMachineTranslationConfig GetConfig(JNIEnv *env, jobject config,
                                                 bool *ok) {
  OfflineMachineTranslationConfig ans;

  *ok = false;
  if (config == nullptr) {
    SHERPA_ONNX_LOGE("OfflineMachineTranslationConfig is null");
    return ans;
  }

  jclass cls = env->GetObjectClass(config);

  SHERPA_ONNX_JNI_READ_STRING(ans.source_language, sourceLanguage, cls, config);
  SHERPA_ONNX_JNI_READ_STRING(ans.target_language, targetLanguage, cls, config);
  SHERPA_ONNX_JNI_READ_INT(ans.max_source_tokens, maxSourceTokens, cls, config);
  SHERPA_ONNX_JNI_READ_INT(ans.max_new_tokens, maxNewTokens, cls, config);
  SHERPA_ONNX_JNI_READ_BOOL(ans.split_text, splitText, cls, config);

  jfieldID model_fid = env->GetFieldID(
      cls, "model",
      "Lcom/k2fsa/sherpa/onnx/OfflineMachineTranslationModelConfig;");
  jobject model = env->GetObjectField(config, model_fid);
  jclass model_cls = env->GetObjectClass(model);

  SHERPA_ONNX_JNI_READ_INT(ans.model_config.num_threads, numThreads, model_cls,
                           model);
  SHERPA_ONNX_JNI_READ_STRING(ans.model_config.provider, provider, model_cls,
                              model);
  SHERPA_ONNX_JNI_READ_BOOL(ans.model_config.debug, debug, model_cls, model);

  jfieldID voxnexus_fid = env->GetFieldID(
      model_cls, "voxnexus",
      "Lcom/k2fsa/sherpa/onnx/OfflineMachineTranslationVoxNexusModelConfig;");
  jobject voxnexus = env->GetObjectField(model, voxnexus_fid);
  jclass voxnexus_cls = env->GetObjectClass(voxnexus);

  ans.model_config.voxnexus.encoder =
      ReadStringFieldUtf8(env, voxnexus_cls, voxnexus, "encoder");
  ans.model_config.voxnexus.decoder =
      ReadStringFieldUtf8(env, voxnexus_cls, voxnexus, "decoder");
  ans.model_config.voxnexus.tokenizer =
      ReadStringFieldUtf8(env, voxnexus_cls, voxnexus, "tokenizer");

  env->DeleteLocalRef(voxnexus_cls);
  env->DeleteLocalRef(voxnexus);
  env->DeleteLocalRef(model_cls);
  env->DeleteLocalRef(model);
  env->DeleteLocalRef(cls);

  *ok = true;
  return ans;
}

}  // namespace sherpa_onnx

SHERPA_ONNX_EXTERN_C
JNIEXPORT jlong JNICALL
Java_com_k2fsa_sherpa_onnx_OfflineMachineTranslation_newFromFile(
    JNIEnv *env, jobject /*obj*/, jobject config) {
  bool ok = false;
  auto native_config = sherpa_onnx::GetConfig(env, config, &ok);

  if (!ok) {
    SHERPA_ONNX_LOGE("Please read the error message carefully");
    return 0;
  }

  if (native_config.model_config.debug) {
    SHERPA_ONNX_LOGE("config:\n%s", native_config.ToString().c_str());
  }

  if (!native_config.Validate()) {
    SHERPA_ONNX_LOGE("Errors found in config!");
    return 0;
  }

  sherpa_onnx::OfflineMachineTranslation *translator = nullptr;
  try {
    translator = new sherpa_onnx::OfflineMachineTranslation(native_config);
  } catch (const std::exception &e) {
    RethrowCxxExceptionAsJava(env, e,
                              "Failed to create OfflineMachineTranslation");
    return 0;
  }

  return reinterpret_cast<jlong>(translator);
}

SHERPA_ONNX_EXTERN_C
JNIEXPORT jlong JNICALL
Java_com_k2fsa_sherpa_onnx_OfflineMachineTranslation_newFromAsset(
    JNIEnv *env, jobject /*obj*/, jobject asset_manager, jobject config) {
#if __ANDROID_API__ >= 9
  AAssetManager *mgr = AAssetManager_fromJava(env, asset_manager);
  if (mgr == nullptr) {
    SHERPA_ONNX_LOGE("Failed to get asset manager: %p", mgr);
    return 0;
  }
#endif

  bool ok = false;
  auto native_config = sherpa_onnx::GetConfig(env, config, &ok);

  if (!ok) {
    SHERPA_ONNX_LOGE("Please read the error message carefully");
    return 0;
  }

  if (native_config.model_config.debug) {
#if __ANDROID_API__
    auto str_vec = sherpa_onnx::SplitString(native_config.ToString(), 128);
    for (const auto &s : str_vec) {
      SHERPA_ONNX_LOGE("%s", s.c_str());
    }
#else
    SHERPA_ONNX_LOGE("%s", native_config.ToString().c_str());
#endif
  }

#if __ANDROID_API__ >= 9
  if (!native_config.Validate(mgr)) {
#else
  if (!native_config.Validate()) {
#endif
    SHERPA_ONNX_LOGE("Errors found in config!");
    return 0;
  }

  sherpa_onnx::OfflineMachineTranslation *translator = nullptr;
  try {
#if __ANDROID_API__ >= 9
    translator = new sherpa_onnx::OfflineMachineTranslation(mgr, native_config);
#else
    translator = new sherpa_onnx::OfflineMachineTranslation(native_config);
#endif
  } catch (const std::exception &e) {
    RethrowCxxExceptionAsJava(env, e,
                              "Failed to create OfflineMachineTranslation");
    return 0;
  }

  return reinterpret_cast<jlong>(translator);
}

SHERPA_ONNX_EXTERN_C
JNIEXPORT void JNICALL
Java_com_k2fsa_sherpa_onnx_OfflineMachineTranslation_delete(JNIEnv *, jobject,
                                                            jlong ptr) {
  delete reinterpret_cast<sherpa_onnx::OfflineMachineTranslation *>(ptr);
}

SHERPA_ONNX_EXTERN_C
JNIEXPORT jlong JNICALL
Java_com_k2fsa_sherpa_onnx_OfflineMachineTranslation_createStreamImpl(
    JNIEnv *, jobject, jlong ptr) {
  auto *translator =
      reinterpret_cast<sherpa_onnx::OfflineMachineTranslation *>(ptr);
  return reinterpret_cast<jlong>(translator->CreateStream().release());
}

SHERPA_ONNX_EXTERN_C
JNIEXPORT jobject JNICALL
Java_com_k2fsa_sherpa_onnx_OfflineMachineTranslation_translateStreamImpl(
    JNIEnv *env, jobject, jlong translator_ptr, jlong stream_ptr,
    jobject callback) {
  auto *translator = reinterpret_cast<sherpa_onnx::OfflineMachineTranslation *>(
      translator_ptr);
  auto *stream = reinterpret_cast<sherpa_onnx::OfflineTextStream *>(stream_ptr);
  const std::string source_text = stream->GetSourceText();

  sherpa_onnx::OfflineTranslationCallback cpp_callback;
  if (callback != nullptr) {
    jobject callback_ref = env->NewLocalRef(callback);
    jclass callback_cls = env->GetObjectClass(callback_ref);
    jmethodID on_chunk = env->GetMethodID(
        callback_cls, "onChunk",
        "(Lcom/k2fsa/sherpa/onnx/OfflineTranslationChunkResult;F)I");

    cpp_callback = [env, callback_ref, callback_cls, on_chunk, &source_text](
                       const auto &chunk, float progress, void *) {
      jobject chunk_result = sherpa_onnx::NewOfflineTranslationChunkResult(
          env, chunk, source_text);
      if (env->ExceptionCheck()) {
        return 0;
      }

      jint should_continue =
          env->CallIntMethod(callback_ref, on_chunk, chunk_result, progress);
      env->DeleteLocalRef(chunk_result);
      if (env->ExceptionCheck()) {
        return 0;
      }

      return static_cast<int32_t>(should_continue);
    };

    translator->TranslateStream(stream, std::move(cpp_callback));
    env->DeleteLocalRef(callback_cls);
    env->DeleteLocalRef(callback_ref);
  } else {
    translator->TranslateStream(stream);
  }

  if (env->ExceptionCheck()) {
    return nullptr;
  }

  return sherpa_onnx::NewOfflineTranslationResult(env, stream->GetResult(),
                                                  source_text);
}
