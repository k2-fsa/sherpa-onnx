// Copyright (c)  2026  Xiaomi Corporation
import 'dart:ffi';

import 'package:ffi/ffi.dart';

import './machine_translation_config.dart';
import './sherpa_onnx_bindings.dart';

export './machine_translation_config.dart';

// Copy a chunk out of C memory. The C pointers are valid only during the
// callback that reports the chunk, so every value is copied here.
OfflineTranslationChunk _chunkFromPtr(
    Pointer<SherpaOnnxOfflineTranslationChunkResult> p) {
  final c = p.ref;
  final tokenIds = <int>[];
  if (c.numTokenIds > 0 && c.tokenIds != nullptr) {
    for (var i = 0; i < c.numTokenIds; ++i) {
      tokenIds.add(c.tokenIds[i]);
    }
  }

  return OfflineTranslationChunk(
    sourceBegin: c.sourceBegin,
    sourceEnd: c.sourceEnd,
    sourceText: c.sourceText == nullptr ? '' : c.sourceText.toDartString(),
    text: c.text == nullptr ? '' : c.text.toDartString(),
    tokenIds: tokenIds,
    inputTokens: c.inputTokens,
    generatedTokens: c.generatedTokens,
    finishReason:
        c.finishReason == nullptr ? '' : c.finishReason.toDartString(),
  );
}

// Copy a result out of C memory. Every value is copied, so the C result can be
// released as soon as this returns.
OfflineTranslationResult _resultFromPtr(
    Pointer<SherpaOnnxOfflineTranslationResult> p) {
  final c = p.ref;
  final chunks = <OfflineTranslationChunk>[];
  if (c.numChunks > 0 && c.chunks != nullptr) {
    for (var i = 0; i < c.numChunks; ++i) {
      chunks.add(_chunkFromPtr(c.chunks + i));
    }
  }

  return OfflineTranslationResult(
    text: c.text == nullptr ? '' : c.text.toDartString(),
    sourceLanguage:
        c.sourceLanguage == nullptr ? '' : c.sourceLanguage.toDartString(),
    targetLanguage:
        c.targetLanguage == nullptr ? '' : c.targetLanguage.toDartString(),
    chunks: chunks,
    inputTokens: c.inputTokens,
    generatedTokens: c.generatedTokens,
    complete: c.complete != 0,
    cancelled: c.cancelled != 0,
    error: c.error == nullptr ? '' : c.error.toDartString(),
  );
}

/// One machine translation request.
///
/// A stream owns the source text, the per-request options, and the result of
/// the last translation. Reuse it by calling [setSourceText] again, which also
/// clears the previous result.
class OfflineTextStream {
  OfflineTextStream._({required this.ptr});

  /// Set the UTF-8 source text of this request and clear the previous result.
  void setSourceText(String text) {
    if (SherpaOnnxBindings.sherpaOnnxOfflineTextStreamSetSourceText == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    final textPtr = text.toNativeUtf8();
    SherpaOnnxBindings.sherpaOnnxOfflineTextStreamSetSourceText
        ?.call(ptr, textPtr);
    calloc.free(textPtr);
  }

  /// Set a per-request option.
  ///
  /// VoxNexus reads the string options `source_language` and
  /// `target_language` and the integer options `max_source_tokens`,
  /// `max_new_tokens` and `split_text`. A per-request option overrides the
  /// value from [OfflineMachineTranslationConfig] for this stream only.
  void setOption({required String key, required String value}) {
    if (SherpaOnnxBindings.sherpaOnnxOfflineTextStreamSetOption == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    final keyPtr = key.toNativeUtf8();
    final valuePtr = value.toNativeUtf8();
    SherpaOnnxBindings.sherpaOnnxOfflineTextStreamSetOption
        ?.call(ptr, keyPtr, valuePtr);
    calloc.free(valuePtr);
    calloc.free(keyPtr);
  }

  /// Return true when a per-request option has been assigned.
  bool hasOption(String key) {
    if (SherpaOnnxBindings.sherpaOnnxOfflineTextStreamHasOption == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    final keyPtr = key.toNativeUtf8();
    final ans = SherpaOnnxBindings.sherpaOnnxOfflineTextStreamHasOption
            ?.call(ptr, keyPtr) ??
        0;
    calloc.free(keyPtr);

    return ans != 0;
  }

  /// Return a per-request option, or an empty string when it is absent.
  String getOption(String key) {
    if (SherpaOnnxBindings.sherpaOnnxOfflineTextStreamGetOption == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    final keyPtr = key.toNativeUtf8();
    final p = SherpaOnnxBindings.sherpaOnnxOfflineTextStreamGetOption
            ?.call(ptr, keyPtr) ??
        nullptr;
    calloc.free(keyPtr);

    if (p == nullptr) {
      return '';
    }

    return p.toDartString();
  }

  /// Release the stream.
  void free() {
    if (SherpaOnnxBindings.sherpaOnnxOfflineMachineTranslationDestroyStream ==
        null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr) {
      return;
    }
    SherpaOnnxBindings.sherpaOnnxOfflineMachineTranslationDestroyStream
        ?.call(ptr);
    ptr = nullptr;
  }

  Pointer<SherpaOnnxOfflineTextStream> ptr;
}

/// Offline machine translation with VoxNexus MT.
///
/// Create one translator, create a stream for each request, set the source
/// text, translate it, then read the result.
class OfflineMachineTranslation {
  OfflineMachineTranslation._({required this.ptr, required this.config});

  /// Create a translator from [config].
  ///
  /// Throws an exception when the C API cannot create the translator, for
  /// example because of an invalid configuration or a missing model file.
  factory OfflineMachineTranslation(
      {required OfflineMachineTranslationConfig config}) {
    if (SherpaOnnxBindings.sherpaOnnxCreateOfflineMachineTranslation == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    final c = calloc<SherpaOnnxOfflineMachineTranslationConfig>();

    final encoderPtr = config.model.voxnexus.encoder.toNativeUtf8();
    final decoderPtr = config.model.voxnexus.decoder.toNativeUtf8();
    final tokenizerPtr = config.model.voxnexus.tokenizer.toNativeUtf8();
    final providerPtr = config.model.provider.toNativeUtf8();
    final sourceLanguagePtr = config.sourceLanguage.toNativeUtf8();
    final targetLanguagePtr = config.targetLanguage.toNativeUtf8();

    c.ref.model.voxnexus.encoder = encoderPtr;
    c.ref.model.voxnexus.decoder = decoderPtr;
    c.ref.model.voxnexus.tokenizer = tokenizerPtr;
    c.ref.model.numThreads = config.model.numThreads;
    c.ref.model.provider = providerPtr;
    c.ref.model.debug = config.model.debug ? 1 : 0;
    c.ref.sourceLanguage = sourceLanguagePtr;
    c.ref.targetLanguage = targetLanguagePtr;
    c.ref.maxSourceTokens = config.maxSourceTokens;
    c.ref.maxNewTokens = config.maxNewTokens;
    // The C API splits the source text when split_text is zero or positive and
    // rejects source text that exceeds the limit when it is negative.
    c.ref.splitText = config.splitText ? 1 : -1;

    final ptr =
        SherpaOnnxBindings.sherpaOnnxCreateOfflineMachineTranslation?.call(c) ??
            nullptr;

    calloc.free(targetLanguagePtr);
    calloc.free(sourceLanguagePtr);
    calloc.free(providerPtr);
    calloc.free(tokenizerPtr);
    calloc.free(decoderPtr);
    calloc.free(encoderPtr);
    calloc.free(c);

    if (ptr == nullptr) {
      throw Exception(
          "Failed to create OfflineMachineTranslation. Please check your config");
    }

    return OfflineMachineTranslation._(ptr: ptr, config: config);
  }

  /// Create a stream for one translation request.
  OfflineTextStream createStream() {
    if (SherpaOnnxBindings.sherpaOnnxOfflineMachineTranslationCreateStream ==
        null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    final p = SherpaOnnxBindings.sherpaOnnxOfflineMachineTranslationCreateStream
            ?.call(ptr) ??
        nullptr;

    if (p == nullptr) {
      throw Exception("Failed to create a machine translation stream");
    }

    return OfflineTextStream._(ptr: p);
  }

  /// Translate the source text of [stream].
  ///
  /// [onChunk] is called after each decoded source chunk with the chunk and
  /// its progress between 0 and 1. Return false to stop before the next
  /// chunk, in which case the result reports `cancelled`.
  void translateStream(
    OfflineTextStream stream, {
    bool Function(OfflineTranslationChunk chunk, double progress)? onChunk,
  }) {
    if (SherpaOnnxBindings.sherpaOnnxOfflineMachineTranslationTranslateStream ==
        null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr) {
      return;
    }

    NativeCallable<SherpaOnnxOfflineMachineTranslationCallbackNative>? wrapper;

    if (onChunk != null) {
      wrapper = NativeCallable<
          SherpaOnnxOfflineMachineTranslationCallbackNative>.isolateLocal((
        Pointer<SherpaOnnxOfflineTranslationChunkResult> chunk,
        double progress,
        Pointer<Void> arg,
      ) {
        // The C API keeps translating while the callback returns non-zero
        // and stops when it returns zero, so a true from onChunk must
        // become 1 here and a false must become 0.
        return onChunk(_chunkFromPtr(chunk), progress) ? 1 : 0;
      }, exceptionalReturn: 0);
    }

    SherpaOnnxBindings.sherpaOnnxOfflineMachineTranslationTranslateStream?.call(
      ptr,
      stream.ptr,
      wrapper?.nativeFunction ?? nullptr,
      nullptr,
    );

    wrapper?.close();
  }

  /// Return the result of the last translation of [stream], or null when the
  /// C API cannot return one.
  OfflineTranslationResult? getResult(OfflineTextStream stream) {
    if (SherpaOnnxBindings.sherpaOnnxOfflineMachineTranslationGetResult ==
        null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    final p = SherpaOnnxBindings.sherpaOnnxOfflineMachineTranslationGetResult
            ?.call(stream.ptr) ??
        nullptr;

    if (p == nullptr) {
      return null;
    }

    final ans = _resultFromPtr(p);
    SherpaOnnxBindings.sherpaOnnxOfflineMachineTranslationDestroyResult
        ?.call(p);

    return ans;
  }

  /// Return the result of the last translation of [stream] as an indented
  /// JSON string, or an empty string when the C API cannot return one.
  String getResultAsJson(OfflineTextStream stream) {
    if (SherpaOnnxBindings.sherpaOnnxOfflineMachineTranslationGetResultAsJson ==
        null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    final p = SherpaOnnxBindings
            .sherpaOnnxOfflineMachineTranslationGetResultAsJson
            ?.call(stream.ptr) ??
        nullptr;

    if (p == nullptr) {
      return '';
    }

    final ans = p.toDartString();
    SherpaOnnxBindings.sherpaOnnxOfflineMachineTranslationFreeText?.call(p);

    return ans;
  }

  /// Release the translator.
  void free() {
    if (SherpaOnnxBindings.sherpaOnnxDestroyOfflineMachineTranslation == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr) {
      return;
    }
    SherpaOnnxBindings.sherpaOnnxDestroyOfflineMachineTranslation?.call(ptr);
    ptr = nullptr;
  }

  Pointer<SherpaOnnxOfflineMachineTranslation> ptr;
  final OfflineMachineTranslationConfig config;
}
