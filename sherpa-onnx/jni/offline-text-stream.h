// sherpa-onnx/jni/offline-text-stream.h
//
// Copyright (c)  2026  Xiaomi Corporation

#ifndef SHERPA_ONNX_JNI_OFFLINE_TEXT_STREAM_H_
#define SHERPA_ONNX_JNI_OFFLINE_TEXT_STREAM_H_

#include <string>

#include "sherpa-onnx/csrc/offline-text-stream.h"
#include "sherpa-onnx/jni/common.h"

namespace sherpa_onnx {

/** Convert one C++ chunk result to an owned Java result object. */
jobject NewOfflineTranslationChunkResult(
    JNIEnv *env, const OfflineTranslationChunkResult &chunk,
    const std::string &source_text);

/** Convert an accumulated C++ translation result to an owned Java object. */
jobject NewOfflineTranslationResult(JNIEnv *env,
                                    const OfflineTranslationResult &result,
                                    const std::string &source_text);

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_JNI_OFFLINE_TEXT_STREAM_H_
