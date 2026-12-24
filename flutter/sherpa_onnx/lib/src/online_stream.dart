// Copyright (c)  2024  Xiaomi Corporation
import 'dart:ffi';
import 'dart:typed_data';
import 'package:ffi/ffi.dart';

import './sherpa_onnx_bindings.dart';

/// Input stream for streaming APIs such as online ASR and keyword spotting.
class OnlineStream {
  /// The user has to call OnlineStream.free() to avoid memory leak.
  OnlineStream({required this.ptr});

  /// Release the native stream.
  void free() {
    if (SherpaOnnxBindings.destroyOnlineStream == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr) {
      return;
    }
    SherpaOnnxBindings.destroyOnlineStream?.call(ptr);
    ptr = nullptr;
  }

  /// If you have List<double> data, then you can use
  /// Float32List.fromList(data) to convert data to Float32List
  ///
  /// See
  ///  https://api.flutter.dev/flutter/dart-core/List-class.html
  /// and
  ///  https://api.flutter.dev/flutter/dart-typed_data/Float32List-class.html
  /// Append waveform samples to the stream.
  ///
  /// [samples] must contain mono floating-point PCM data normalized to
  /// `[-1, 1]`. Feed your audio in chunks, then call [inputFinished] after the
  /// last chunk if you want the recognizer to flush trailing context.
  void acceptWaveform({required Float32List samples, required int sampleRate}) {
    if (SherpaOnnxBindings.onlineStreamAcceptWaveform == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr) {
      return;
    }

    final n = samples.length;
    final Pointer<Float> p = calloc<Float>(n);

    final pList = p.asTypedList(n);
    pList.setAll(0, samples);

    SherpaOnnxBindings.onlineStreamAcceptWaveform?.call(ptr, sampleRate, p, n);

    calloc.free(p);
  }

  /// Mark the end of input.
  void inputFinished() {
    if (SherpaOnnxBindings.onlineStreamInputFinished == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr) {
      return;
    }
    SherpaOnnxBindings.onlineStreamInputFinished?.call(ptr);
  }

  /// Set a string option on the underlying stream.
  ///
  /// For multilingual Nemotron models, use `key: 'language'` with values such
  /// as `ja` or `auto`.
  void setOption({required String key, required String value}) {
    if (SherpaOnnxBindings.onlineStreamSetOption == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr) {
      return;
    }

    final pKey = key.toNativeUtf8();
    final pValue = value.toNativeUtf8();
    SherpaOnnxBindings.onlineStreamSetOption?.call(ptr, pKey, pValue);
    calloc.free(pKey);
    calloc.free(pValue);
  }

  /// Get a string option of the underlying stream. Returns '' if the option
  /// does not exist. The value is copied from the stream, which owns the
  /// original.
  String getOption({required String key}) {
    if (SherpaOnnxBindings.onlineStreamGetOption == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr) {
      return '';
    }

    final pKey = key.toNativeUtf8();
    final p =
        SherpaOnnxBindings.onlineStreamGetOption?.call(ptr, pKey) ?? nullptr;
    calloc.free(pKey);

    if (p == nullptr) {
      return '';
    }

    return p.toDartString();
  }

  /// Return whether the underlying stream has the option [key].
  bool hasOption({required String key}) {
    if (SherpaOnnxBindings.onlineStreamHasOption == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr) {
      return false;
    }

    final pKey = key.toNativeUtf8();
    final ans = SherpaOnnxBindings.onlineStreamHasOption?.call(ptr, pKey) ?? 0;
    calloc.free(pKey);

    return ans != 0;
  }

  /// Get the log probs of the last decoded chunk of a streaming CTC model.
  /// Returns one list per output frame, or an empty list if there are none.
  ///
  /// Call `setOption(key: 'return_ctc_log_probs', value: '1')` before decoding.
  /// Not supported with RKNN.
  List<Float32List> getCtcLogProbs() {
    if (SherpaOnnxBindings.onlineStreamGetCtcLogProbs == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr) {
      return [];
    }

    final pNumFrames = calloc<Int32>();
    final pVocabSize = calloc<Int32>();
    final p =
        SherpaOnnxBindings.onlineStreamGetCtcLogProbs?.call(
          ptr,
          pNumFrames,
          pVocabSize,
        ) ??
        nullptr;
    final numFrames = pNumFrames.value;
    final vocabSize = pVocabSize.value;
    calloc.free(pNumFrames);
    calloc.free(pVocabSize);

    if (p == nullptr) {
      return [];
    }

    final logProbs = p.asTypedList(numFrames * vocabSize);
    return List.generate(
      numFrames,
      (i) => logProbs.sublist(i * vocabSize, (i + 1) * vocabSize),
    );
  }

  Pointer<SherpaOnnxOnlineStream> ptr;
}
