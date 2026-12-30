// Copyright (c)  2026  Xiaomi Corporation
import 'dart:ffi';

import 'package:ffi/ffi.dart';

import './offline_machine_translation_config.dart';
import './offline_text_stream.dart';
import './sherpa_onnx_bindings.dart';
import './utils.dart';

export './offline_machine_translation_config.dart';

/// Offline machine translator. See `dart-api-examples/machine-translation/`.
class OfflineMachineTranslation {
  OfflineMachineTranslation.fromPtr({required this.ptr, required this.config});

  OfflineMachineTranslation._({required this.ptr, required this.config});

  /// Create a translator from [config].
  factory OfflineMachineTranslation(
      {required OfflineMachineTranslationConfig config}) {
    if (SherpaOnnxBindings.sherpaOnnxCreateOfflineMachineTranslation == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    final c = calloc<SherpaOnnxOfflineMachineTranslationConfig>();

    final encoderPtr = config.model.voxnexus.encoder.toNativeUtf8();
    c.ref.model.voxnexus.encoder = encoderPtr;

    final decoderPtr = config.model.voxnexus.decoder.toNativeUtf8();
    c.ref.model.voxnexus.decoder = decoderPtr;

    final tokenizerPtr = config.model.voxnexus.tokenizer.toNativeUtf8();
    c.ref.model.voxnexus.tokenizer = tokenizerPtr;

    c.ref.model.numThreads = config.model.numThreads;

    final providerPtr = config.model.provider.toNativeUtf8();
    c.ref.model.provider = providerPtr;

    c.ref.model.debug = config.model.debug ? 1 : 0;

    final sourceLanguagePtr = config.sourceLanguage.toNativeUtf8();
    c.ref.sourceLanguage = sourceLanguagePtr;

    final targetLanguagePtr = config.targetLanguage.toNativeUtf8();
    c.ref.targetLanguage = targetLanguagePtr;

    c.ref.maxSourceTokens = config.maxSourceTokens;
    c.ref.maxNewTokens = config.maxNewTokens;

    // The C API treats 0 as unset, which enables splitting.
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
          "Failed to create offline machine translation. Please check your config");
    }

    return OfflineMachineTranslation._(ptr: ptr, config: config);
  }

  /// Release the native translator. Free its streams first. It throws a
  /// [StateError] while a translation is running, for example in its callback.
  void free() {
    if (SherpaOnnxBindings.sherpaOnnxDestroyOfflineMachineTranslation == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr) {
      return;
    }

    if (_numRunning > 0) {
      throw StateError('Cannot free a translator while it is translating');
    }

    SherpaOnnxBindings.sherpaOnnxDestroyOfflineMachineTranslation?.call(ptr);
    ptr = nullptr;
  }

  /// Create an empty stream. Release it with [OfflineTextStream.free].
  OfflineTextStream createStream() {
    if (SherpaOnnxBindings.sherpaOnnxOfflineMachineTranslationCreateStream ==
        null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    final p = SherpaOnnxBindings.sherpaOnnxOfflineMachineTranslationCreateStream
            ?.call(ptr) ??
        nullptr;

    if (p == nullptr) {
      throw Exception("Failed to create offline text stream");
    }

    return OfflineTextStream(ptr: p);
  }

  /// Translate the source text of [stream] and return a copy of the result.
  ///
  /// It blocks the current isolate until the translation ends. Check
  /// [OfflineTranslationResult.complete] and [OfflineTranslationResult.error]:
  /// an invalid request, for example an unknown language, does not throw.
  ///
  /// [callback] runs after each decoded chunk. `progress` is in (0, 1]. Return
  /// 0 to stop before the next chunk and 1 to continue. An exception in the
  /// callback stops the translation and is rethrown.
  OfflineTranslationResult translateStream({
    required OfflineTextStream stream,
    int Function(OfflineTranslationChunkResult chunk, double progress)?
        callback,
  }) {
    if (SherpaOnnxBindings.sherpaOnnxOfflineMachineTranslationTranslateStream ==
            null ||
        SherpaOnnxBindings.sherpaOnnxOfflineMachineTranslationGetResult ==
            null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr || stream.ptr == nullptr) {
      throw Exception("The translator or the stream has been freed");
    }

    if (stream.isTranslating) {
      throw StateError('The stream is already being translated');
    }

    if (callback == null) {
      SherpaOnnxBindings.sherpaOnnxOfflineMachineTranslationTranslateStream
          ?.call(ptr, stream.ptr, nullptr, nullptr);
    } else {
      Object? error;
      StackTrace? stackTrace;

      final wrapper = NativeCallable<
              SherpaOnnxOfflineMachineTranslationCallbackNative>.isolateLocal(
          (Pointer<SherpaOnnxOfflineTranslationChunkResult> chunk,
              double progress, Pointer<Void> userData) {
        try {
          return callback(_toChunkResult(chunk.ref), progress);
        } catch (e, s) {
          error = e;
          stackTrace = s;
          return 0;
        }
      }, exceptionalReturn: 0);

      // The callback must not free what the native code is still using.
      ++_numRunning;
      stream.isTranslating = true;
      SherpaOnnxBindings.sherpaOnnxOfflineMachineTranslationTranslateStream
          ?.call(ptr, stream.ptr, wrapper.nativeFunction, nullptr);
      stream.isTranslating = false;
      --_numRunning;

      wrapper.close();

      if (error != null) {
        Error.throwWithStackTrace(error!, stackTrace!);
      }
    }

    final p = SherpaOnnxBindings.sherpaOnnxOfflineMachineTranslationGetResult
            ?.call(stream.ptr) ??
        nullptr;

    if (p == nullptr) {
      throw Exception("Failed to get the translation result");
    }

    final r = p.ref;
    final ans = OfflineTranslationResult(
      text: toDartString(r.text),
      sourceLanguage: toDartString(r.sourceLanguage),
      targetLanguage: toDartString(r.targetLanguage),
      chunks: [
        for (var i = 0; i < r.numChunks; ++i) _toChunkResult(r.chunks[i]),
      ],
      inputTokens: r.inputTokens,
      generatedTokens: r.generatedTokens,
      complete: r.complete != 0,
      cancelled: r.cancelled != 0,
      error: toDartString(r.error),
    );

    SherpaOnnxBindings.sherpaOnnxOfflineMachineTranslationDestroyResult
        ?.call(p);

    return ans;
  }

  static OfflineTranslationChunkResult _toChunkResult(
      SherpaOnnxOfflineTranslationChunkResult c) {
    return OfflineTranslationChunkResult(
      sourceBegin: c.sourceBegin,
      sourceEnd: c.sourceEnd,
      sourceText: toDartString(c.sourceText),
      text: toDartString(c.text),
      tokenIds: [for (var i = 0; i < c.numTokenIds; ++i) c.tokenIds[i]],
      inputTokens: c.inputTokens,
      generatedTokens: c.generatedTokens,
      finishReason: toDartString(c.finishReason),
    );
  }

  Pointer<SherpaOnnxOfflineMachineTranslation> ptr;
  final OfflineMachineTranslationConfig config;

  // A callback can translate another stream, so more than one can be running.
  int _numRunning = 0;
}
