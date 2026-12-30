// Copyright (c)  2026  Xiaomi Corporation
import 'dart:ffi';

import 'package:ffi/ffi.dart';

import './sherpa_onnx_bindings.dart';
import './utils.dart';

/// Input stream for offline machine translation.
///
/// One stream can be reused for several requests. Changing its source text or
/// freeing it while it is being translated, for example from the translation
/// callback, throws a [StateError].
class OfflineTextStream {
  /// The user has to call [OfflineTextStream.free]() to avoid memory leak.
  OfflineTextStream({required this.ptr});

  /// Release the native stream.
  void free() {
    if (SherpaOnnxBindings.sherpaOnnxOfflineMachineTranslationDestroyStream ==
        null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr) {
      return;
    }

    if (isTranslating) {
      throw StateError('Cannot free a stream while it is being translated');
    }

    SherpaOnnxBindings.sherpaOnnxOfflineMachineTranslationDestroyStream
        ?.call(ptr);
    ptr = nullptr;
  }

  /// Set the source text and clear the previous result. Options are kept.
  ///
  /// [text] must not contain NUL characters. The C API would drop everything
  /// after the first one.
  void setSourceText(String text) {
    if (SherpaOnnxBindings.sherpaOnnxOfflineTextStreamSetSourceText == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr) {
      return;
    }

    if (isTranslating) {
      throw StateError('Cannot change a stream while it is being translated');
    }

    if (text.contains('\x00')) {
      throw ArgumentError('The source text must not contain NUL characters');
    }

    final pText = text.toNativeUtf8();
    SherpaOnnxBindings.sherpaOnnxOfflineTextStreamSetSourceText
        ?.call(ptr, pText);
    calloc.free(pText);
  }

  /// Set a string option on the underlying stream. It overrides the
  /// configuration of the translator for this stream.
  ///
  /// VoxNexus recognizes `source_language`, `target_language`,
  /// `max_source_tokens`, `max_new_tokens`, and `split_text`. Use `0` to
  /// disable `split_text` and `1` to enable it.
  void setOption({required String key, required String value}) {
    if (SherpaOnnxBindings.sherpaOnnxOfflineTextStreamSetOption == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr) {
      return;
    }

    final pKey = key.toNativeUtf8();
    final pValue = value.toNativeUtf8();
    SherpaOnnxBindings.sherpaOnnxOfflineTextStreamSetOption
        ?.call(ptr, pKey, pValue);
    calloc.free(pKey);
    calloc.free(pValue);
  }

  /// Get a string option of the underlying stream. Returns '' if the option
  /// does not exist. The value is copied from the stream, which owns the
  /// original.
  String getOption({required String key}) {
    if (SherpaOnnxBindings.sherpaOnnxOfflineTextStreamGetOption == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr) {
      return '';
    }

    final pKey = key.toNativeUtf8();
    final p = SherpaOnnxBindings.sherpaOnnxOfflineTextStreamGetOption
            ?.call(ptr, pKey) ??
        nullptr;
    calloc.free(pKey);

    if (p == nullptr) {
      return '';
    }

    return toDartString(p);
  }

  /// Return whether the underlying stream has the option [key].
  bool hasOption({required String key}) {
    if (SherpaOnnxBindings.sherpaOnnxOfflineTextStreamHasOption == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr) {
      return false;
    }

    final pKey = key.toNativeUtf8();
    final ans = SherpaOnnxBindings.sherpaOnnxOfflineTextStreamHasOption
            ?.call(ptr, pKey) ??
        0;
    calloc.free(pKey);

    return ans != 0;
  }

  Pointer<SherpaOnnxOfflineTextStream> ptr;

  /// true while a translator uses this stream. The translator sets it.
  bool isTranslating = false;
}
