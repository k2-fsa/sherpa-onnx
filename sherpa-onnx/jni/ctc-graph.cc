// sherpa-onnx/jni/ctc-graph.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/jni/ctc-graph.h"

#include <utility>

#include "sherpa-onnx/csrc/fst-utils.h"
#include "sherpa-onnx/jni/common.h"

SHERPA_ONNX_EXTERN_C
JNIEXPORT jlong JNICALL Java_com_k2fsa_sherpa_onnx_CtcGraph_newFromFile(
    JNIEnv *env, jobject /*obj*/, jstring filename) {
  const char *p = env->GetStringUTFChars(filename, nullptr);
  auto graph = sherpa_onnx::ReadCtcGraph(p);
  env->ReleaseStringUTFChars(filename, p);

  if (!graph) {
    return 0;
  }

  // The user is responsible to free the returned pointer.
  //
  // See Java_com_k2fsa_sherpa_onnx_CtcGraph_delete() below
  return reinterpret_cast<jlong>(new sherpa_onnx::CtcGraph{std::move(graph)});
}

SHERPA_ONNX_EXTERN_C
JNIEXPORT void JNICALL Java_com_k2fsa_sherpa_onnx_CtcGraph_delete(
    JNIEnv * /*env*/, jobject /*obj*/, jlong ptr) {
  delete reinterpret_cast<sherpa_onnx::CtcGraph *>(ptr);
}
