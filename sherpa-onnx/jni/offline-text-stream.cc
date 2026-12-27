// sherpa-onnx/jni/offline-text-stream.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/jni/offline-text-stream.h"

#include <string>
#include <vector>

namespace sherpa_onnx {

jobject NewOfflineTranslationChunkResult(
    JNIEnv *env, const OfflineTranslationChunkResult &chunk,
    const std::string &source_text) {
  jclass cls =
      env->FindClass("com/k2fsa/sherpa/onnx/OfflineTranslationChunkResult");
  jmethodID constructor = env->GetMethodID(
      cls, "<init>",
      "(JJLjava/lang/String;Ljava/lang/String;[JJJLjava/lang/String;)V");

  std::string source_chunk = source_text.substr(
      chunk.source_begin, chunk.source_end - chunk.source_begin);
  jstring source = SafeNewStringUTF(env, source_chunk);
  jstring text = SafeNewStringUTF(env, chunk.text);

  std::vector<jlong> token_ids;
  token_ids.reserve(chunk.token_ids.size());
  for (int64_t id : chunk.token_ids) {
    token_ids.push_back(static_cast<jlong>(id));
  }

  jlongArray token_ids_array =
      env->NewLongArray(static_cast<jsize>(token_ids.size()));
  if (!token_ids.empty()) {
    env->SetLongArrayRegion(token_ids_array, 0,
                            static_cast<jsize>(token_ids.size()),
                            token_ids.data());
  }

  jstring finish_reason = SafeNewStringUTF(env, chunk.finish_reason);
  jobject ans =
      env->NewObject(cls, constructor, static_cast<jlong>(chunk.source_begin),
                     static_cast<jlong>(chunk.source_end), source, text,
                     token_ids_array, static_cast<jlong>(chunk.input_tokens),
                     static_cast<jlong>(chunk.generated_tokens), finish_reason);

  env->DeleteLocalRef(finish_reason);
  env->DeleteLocalRef(token_ids_array);
  env->DeleteLocalRef(text);
  env->DeleteLocalRef(source);
  env->DeleteLocalRef(cls);
  return ans;
}

jobject NewOfflineTranslationResult(JNIEnv *env,
                                    const OfflineTranslationResult &result,
                                    const std::string &source_text) {
  jclass cls = env->FindClass("com/k2fsa/sherpa/onnx/OfflineTranslationResult");
  jmethodID constructor = env->GetMethodID(
      cls, "<init>",
      "(Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;Ljava/util/"
      "List;JJZZLjava/lang/String;)V");

  jstring text = SafeNewStringUTF(env, result.text);
  jstring source_language = SafeNewStringUTF(env, result.source_language);
  jstring target_language = SafeNewStringUTF(env, result.target_language);
  jstring error = SafeNewStringUTF(env, result.error);

  jclass list_cls = env->FindClass("java/util/ArrayList");
  jmethodID list_constructor = env->GetMethodID(list_cls, "<init>", "()V");
  jmethodID add = env->GetMethodID(list_cls, "add", "(Ljava/lang/Object;)Z");
  jobject chunks = env->NewObject(list_cls, list_constructor);

  for (const auto &chunk : result.chunks) {
    jobject item = NewOfflineTranslationChunkResult(env, chunk, source_text);
    env->CallBooleanMethod(chunks, add, item);
    env->DeleteLocalRef(item);
  }

  jobject ans =
      env->NewObject(cls, constructor, text, source_language, target_language,
                     chunks, static_cast<jlong>(result.input_tokens),
                     static_cast<jlong>(result.generated_tokens),
                     static_cast<jboolean>(result.complete),
                     static_cast<jboolean>(result.cancelled), error);

  env->DeleteLocalRef(chunks);
  env->DeleteLocalRef(list_cls);
  env->DeleteLocalRef(error);
  env->DeleteLocalRef(target_language);
  env->DeleteLocalRef(source_language);
  env->DeleteLocalRef(text);
  env->DeleteLocalRef(cls);
  return ans;
}

}  // namespace sherpa_onnx

SHERPA_ONNX_EXTERN_C
JNIEXPORT void JNICALL
Java_com_k2fsa_sherpa_onnx_OfflineTextStream_setSourceTextImpl(JNIEnv *env,
                                                               jobject,
                                                               jlong ptr,
                                                               jstring text) {
  auto *stream = reinterpret_cast<sherpa_onnx::OfflineTextStream *>(ptr);
  stream->SetSourceText(JStringToUtf8(env, text));
}

SHERPA_ONNX_EXTERN_C
JNIEXPORT jstring JNICALL
Java_com_k2fsa_sherpa_onnx_OfflineTextStream_getSourceTextImpl(JNIEnv *env,
                                                               jobject,
                                                               jlong ptr) {
  auto *stream = reinterpret_cast<sherpa_onnx::OfflineTextStream *>(ptr);
  return SafeNewStringUTF(env, stream->GetSourceText());
}

SHERPA_ONNX_EXTERN_C
JNIEXPORT void JNICALL
Java_com_k2fsa_sherpa_onnx_OfflineTextStream_setOptionImpl(JNIEnv *env, jobject,
                                                           jlong ptr,
                                                           jstring key,
                                                           jstring value) {
  auto *stream = reinterpret_cast<sherpa_onnx::OfflineTextStream *>(ptr);
  stream->SetOption(JStringToUtf8(env, key), JStringToUtf8(env, value));
}

SHERPA_ONNX_EXTERN_C
JNIEXPORT jboolean JNICALL
Java_com_k2fsa_sherpa_onnx_OfflineTextStream_hasOptionImpl(JNIEnv *env, jobject,
                                                           jlong ptr,
                                                           jstring key) {
  auto *stream = reinterpret_cast<sherpa_onnx::OfflineTextStream *>(ptr);
  return stream->HasOption(JStringToUtf8(env, key));
}

SHERPA_ONNX_EXTERN_C
JNIEXPORT jstring JNICALL
Java_com_k2fsa_sherpa_onnx_OfflineTextStream_getOptionImpl(JNIEnv *env, jobject,
                                                           jlong ptr,
                                                           jstring key) {
  auto *stream = reinterpret_cast<sherpa_onnx::OfflineTextStream *>(ptr);
  return SafeNewStringUTF(env, stream->GetOption(JStringToUtf8(env, key)));
}

SHERPA_ONNX_EXTERN_C
JNIEXPORT jobject JNICALL
Java_com_k2fsa_sherpa_onnx_OfflineTextStream_getResultImpl(JNIEnv *env, jobject,
                                                           jlong ptr) {
  auto *stream = reinterpret_cast<sherpa_onnx::OfflineTextStream *>(ptr);
  return sherpa_onnx::NewOfflineTranslationResult(env, stream->GetResult(),
                                                  stream->GetSourceText());
}

SHERPA_ONNX_EXTERN_C
JNIEXPORT void JNICALL Java_com_k2fsa_sherpa_onnx_OfflineTextStream_delete(
    JNIEnv *, jobject, jlong ptr) {
  delete reinterpret_cast<sherpa_onnx::OfflineTextStream *>(ptr);
}
