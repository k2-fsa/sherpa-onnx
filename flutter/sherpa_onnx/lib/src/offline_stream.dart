// Copyright (c)  2024  Xiaomi Corporation
import 'dart:ffi';
import 'dart:typed_data';
import 'package:ffi/ffi.dart';

import './sherpa_onnx_bindings.dart';

// Track addresses in the owning isolate so a second wrapper around the same
// pointer cannot free or use it while the worker is decoding.
final _decoding = <int>{};

void checkNotDecoding(Pointer<NativeType> ptr) {
  if (_decoding.contains(ptr.address)) {
    throw StateError('Wait for decodeAsync to finish before using this object');
  }
}

Future<void> runOfflineDecode(
  Pointer<SherpaOnnxOfflineRecognizer> recognizer,
  OfflineStream stream,
  Future<void> Function(int, int) decode,
) async {
  checkNotDecoding(recognizer);
  final recognizerAddress = recognizer.address;
  final streamAddress = stream.ptr.address;
  if (recognizerAddress == 0 || streamAddress == 0) {
    throw StateError('The recognizer or stream has been freed');
  }
  if (!stream._hasSamples) {
    throw StateError('Call acceptWaveform with non-empty samples first');
  }

  _decoding.add(recognizerAddress);
  _decoding.add(streamAddress);
  try {
    await decode(recognizerAddress, streamAddress);
  } finally {
    _decoding.remove(streamAddress);
    _decoding.remove(recognizerAddress);
  }
}

/// Input stream for offline APIs such as offline ASR, audio tagging, and
/// spoken language identification.
class OfflineStream {
  /// The user has to call OfflineStream.free() to avoid memory leak.
  OfflineStream({required Pointer<SherpaOnnxOfflineStream> ptr}) : _ptr = ptr;

  bool _hasSamples = false;

  /// Release the native stream.
  void free() {
    if (SherpaOnnxBindings.destroyOfflineStream == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr) {
      return;
    }
    SherpaOnnxBindings.destroyOfflineStream?.call(ptr);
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
  /// `[-1, 1]`. [sampleRate] should match the model expectation, typically
  /// 16000 for the provided examples.
  void acceptWaveform({required Float32List samples, required int sampleRate}) {
    if (SherpaOnnxBindings.acceptWaveformOffline == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr) {
      return;
    }

    final n = samples.length;
    final Pointer<Float> p = calloc<Float>(n);

    final pList = p.asTypedList(n);
    pList.setAll(0, samples);

    try {
      SherpaOnnxBindings.acceptWaveformOffline!.call(ptr, sampleRate, p, n);
      _hasSamples = _hasSamples || n > 0;
    } finally {
      calloc.free(p);
    }
  }

  /// Set a string option on the underlying stream.
  void setOption({required String key, required String value}) {
    if (SherpaOnnxBindings.offlineStreamSetOption == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr) {
      return;
    }

    final pKey = key.toNativeUtf8();
    final pValue = value.toNativeUtf8();
    SherpaOnnxBindings.offlineStreamSetOption?.call(ptr, pKey, pValue);
    calloc.free(pKey);
    calloc.free(pValue);
  }

  /// Get a string option of the underlying stream. Returns '' if the option
  /// does not exist. The value is copied from the stream, which owns the
  /// original.
  String getOption({required String key}) {
    if (SherpaOnnxBindings.offlineStreamGetOption == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr) {
      return '';
    }

    final pKey = key.toNativeUtf8();
    final p =
        SherpaOnnxBindings.offlineStreamGetOption?.call(ptr, pKey) ?? nullptr;
    calloc.free(pKey);

    if (p == nullptr) {
      return '';
    }

    return p.toDartString();
  }

  /// Return whether the underlying stream has the option [key].
  bool hasOption({required String key}) {
    if (SherpaOnnxBindings.offlineStreamHasOption == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr) {
      return false;
    }

    final pKey = key.toNativeUtf8();
    final ans = SherpaOnnxBindings.offlineStreamHasOption?.call(ptr, pKey) ?? 0;
    calloc.free(pKey);

    return ans != 0;
  }

  Pointer<SherpaOnnxOfflineStream> _ptr;

  Pointer<SherpaOnnxOfflineStream> get ptr {
    checkNotDecoding(_ptr);
    return _ptr;
  }

  set ptr(Pointer<SherpaOnnxOfflineStream> value) {
    checkNotDecoding(_ptr);
    if (value != _ptr) {
      _hasSamples = false;
    }
    _ptr = value;
  }
}
