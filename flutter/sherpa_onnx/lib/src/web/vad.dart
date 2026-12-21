// Copyright (c)  2026  Xiaomi Corporation
// Web implementation of VAD using dart:js_interop.
import 'dart:js_interop';
import 'dart:js_interop_unsafe';
import 'dart:typed_data';

import '../vad_config.dart';
import 'online_stream.dart';
import 'init.dart';

export '../vad_config.dart';

/// Convert a JavaScript value holding an integer into a Dart [int].
///
/// Positions in the C API are `int64_t` (see issue #3635), so depending on the
/// JS wrapper version they may arrive as a JS number or as a JS `BigInt`.
/// A JS number is only exact up to 2^53; a `BigInt` is converted through its
/// decimal string so no precision is lost.
int _jsToInt(JSAny? value) {
  if (value == null) return 0;
  if (value is JSNumber) return value.toDartInt;
  // JSBigInt: round-trip via String for a lossless conversion.
  final strFn = globalContext.getProperty('String'.toJS) as JSFunction;
  final s = strFn.callAsFunction(null, value) as JSString;
  return int.parse(s.toDart);
}

/// Convert a Dart [int] sample position into a JS value for the wrappers.
///
/// Uses `BigInt` when the value is outside the exact integer range of a JS
/// number (2^53) so the int64 position survives the boundary intact. The JS
/// wrapper accepts both forms.
JSAny _intToJs(int value) {
  if (value >= -9007199254740992 && value <= 9007199254740992) {
    return value.toJS;
  }
  final bigIntFn = globalContext.getProperty('BigInt'.toJS) as JSFunction;
  return bigIntFn.callAsFunction(null, value.toString().toJS) as JSAny;
}

/// Circular sample buffer used by VAD-related pipelines (web implementation).
class CircularBuffer {
  CircularBuffer.fromPtr({required this.ptr});
  CircularBuffer._({required this.ptr});

  factory CircularBuffer({required int capacity}) {
    final m = getModule();
    final cbClass =
        globalContext.getProperty('CircularBuffer'.toJS) as JSFunction?;
    if (cbClass == null) {
      throw StateError('CircularBuffer not found. Is sherpa-onnx-vad.js loaded?');
    }
    final handle = cbClass.callAsConstructor(capacity.toJS, m);
    if (handle == null) {
      throw Exception('Failed to create CircularBuffer');
    }
    return CircularBuffer._(ptr: handle);
  }

  void free() {
    if (_freed) return;
    final handle = ptr as JSObject;
    final freeFn = handle.getProperty('free'.toJS) as JSFunction?;
    freeFn?.callAsFunction(handle);
    _freed = true;
  }

  void push(Float32List data) {
    final handle = ptr as JSObject;
    final pushFn = handle.getProperty('push'.toJS) as JSFunction?;
    // Convert Float32List to JS Float32Array.
    final float32Ctor =
        globalContext.getProperty('Float32Array'.toJS) as JSFunction;
    final jsArray = float32Ctor.callAsConstructor(data.buffer.toJS);
    pushFn?.callAsFunction(handle, jsArray);
  }

  Float32List get({required int startIndex, required int n}) {
    final handle = ptr as JSObject;
    final getFn = handle.getProperty('get'.toJS) as JSFunction?;
    if (getFn == null) return Float32List(0);
    final result = getFn.callAsFunction(handle, _intToJs(startIndex), n.toJS);
    if (result == null) return Float32List(0);
    return (result as JSFloat32Array).toDart;
  }

  void pop(int n) {
    final handle = ptr as JSObject;
    final popFn = handle.getProperty('pop'.toJS) as JSFunction?;
    popFn?.callAsFunction(handle, n.toJS);
  }

  void reset() {
    final handle = ptr as JSObject;
    final resetFn = handle.getProperty('reset'.toJS) as JSFunction?;
    resetFn?.callAsFunction(handle);
  }

  int get size {
    final handle = ptr as JSObject;
    final sizeFn = handle.getProperty('size'.toJS) as JSFunction?;
    if (sizeFn == null) return 0;
    final result = sizeFn.callAsFunction(handle);
    return _jsToInt(result);
  }

  /// Absolute stream position of the oldest stored sample (int64 in C).
  int get head {
    final handle = ptr as JSObject;
    final headFn = handle.getProperty('head'.toJS) as JSFunction?;
    if (headFn == null) return 0;
    final result = headFn.callAsFunction(handle);
    return _jsToInt(result);
  }

  dynamic ptr;
  bool _freed = false;
}

/// Voice activity detector that emits [SpeechSegment] objects (web implementation).
class VoiceActivityDetector {
  VoiceActivityDetector.fromPtr({required this.ptr, required this.config});
  VoiceActivityDetector._({required this.ptr, required this.config});

  factory VoiceActivityDetector(
      {required VadModelConfig config, required double bufferSizeInSeconds}) {
    final m = getModule();

    // Use createVad from sherpa-onnx-vad.js.
    final createFn =
        globalContext.getProperty('createVad'.toJS) as JSFunction?;
    if (createFn == null) {
      throw StateError('createVad not found. Is sherpa-onnx-vad.js loaded?');
    }

    // Build config JSON.
    final jsConfig = JSObject();

    final sileroVad = JSObject();
    sileroVad['model'] = config.sileroVad.model.toJS;
    sileroVad['threshold'] = config.sileroVad.threshold.toJS;
    sileroVad['minSilenceDuration'] = config.sileroVad.minSilenceDuration.toJS;
    sileroVad['minSpeechDuration'] = config.sileroVad.minSpeechDuration.toJS;
    sileroVad['windowSize'] = config.sileroVad.windowSize.toJS;
    sileroVad['maxSpeechDuration'] = config.sileroVad.maxSpeechDuration.toJS;
    jsConfig['sileroVad'] = sileroVad;

    final tenVad = JSObject();
    tenVad['model'] = config.tenVad.model.toJS;
    tenVad['threshold'] = config.tenVad.threshold.toJS;
    tenVad['minSilenceDuration'] = config.tenVad.minSilenceDuration.toJS;
    tenVad['minSpeechDuration'] = config.tenVad.minSpeechDuration.toJS;
    tenVad['windowSize'] = config.tenVad.windowSize.toJS;
    tenVad['maxSpeechDuration'] = config.tenVad.maxSpeechDuration.toJS;
    jsConfig['tenVad'] = tenVad;

    final fireRedVad = JSObject();
    fireRedVad['model'] = config.fireRedVad.model.toJS;
    fireRedVad['threshold'] = config.fireRedVad.threshold.toJS;
    fireRedVad['minSilenceDuration'] =
        config.fireRedVad.minSilenceDuration.toJS;
    fireRedVad['minSpeechDuration'] = config.fireRedVad.minSpeechDuration.toJS;
    fireRedVad['maxSpeechDuration'] = config.fireRedVad.maxSpeechDuration.toJS;
    jsConfig['fireRedVad'] = fireRedVad;

    final nomo = config.nomoPvad;
    final nomoPvad = JSObject();
    nomoPvad['model'] = nomo.model.toJS;
    nomoPvad['speakerEmbedding'] = Float32List.fromList(nomo.speakerEmbedding).toJS;
    nomoPvad['speakerEmbeddingFile'] = nomo.speakerEmbeddingFile.toJS;
    nomoPvad['threshold'] = nomo.threshold.toJS;
    nomoPvad['minSilenceDuration'] = nomo.minSilenceDuration.toJS;
    nomoPvad['minSpeechDuration'] = nomo.minSpeechDuration.toJS;
    nomoPvad['maxSpeechDuration'] = nomo.maxSpeechDuration.toJS;
    nomoPvad['negThreshold'] = nomo.negThreshold.toJS;
    jsConfig['nomoPvad'] = nomoPvad;

    jsConfig['sampleRate'] = config.sampleRate.toJS;
    jsConfig['numThreads'] = config.numThreads.toJS;
    jsConfig['provider'] = config.provider.toJS;
    jsConfig['debug'] = config.debug.toJS;
    jsConfig['bufferSizeInSeconds'] = bufferSizeInSeconds.toJS;

    final handle = createFn.callAsFunction(null, m, jsConfig);
    if (handle == null) {
      throw Exception('Failed to create VoiceActivityDetector');
    }

    return VoiceActivityDetector._(ptr: handle, config: config);
  }

  void free() {
    if (_freed) return;
    final handle = ptr as JSObject;
    final freeFn = handle.getProperty('free'.toJS) as JSFunction?;
    freeFn?.callAsFunction(handle);
    _freed = true;
  }

  void acceptWaveform(Float32List samples) {
    final handle = ptr as JSObject;
    final fn = handle.getProperty('acceptWaveform'.toJS) as JSFunction?;
    // Convert Float32List to JS Float32Array.
    final float32Ctor =
        globalContext.getProperty('Float32Array'.toJS) as JSFunction;
    final jsArray = float32Ctor.callAsConstructor(samples.buffer.toJS);
    fn?.callAsFunction(handle, jsArray);
  }

  OnlineStream createStream() {
    final handle = ptr as JSObject;
    final fn = handle.getProperty('createStream'.toJS) as JSFunction?;
    final stream = fn?.callAsFunction(handle);
    if (stream == null) {
      throw StateError('Failed to create VAD stream');
    }
    return OnlineStream(ptr: stream);
  }

  bool isReady(OnlineStream stream) {
    final handle = ptr as JSObject;
    final fn = handle.getProperty('isReady'.toJS) as JSFunction?;
    return (fn?.callAsFunction(handle, stream.ptr) as JSBoolean).toDart;
  }

  void process(OnlineStream stream) {
    final handle = ptr as JSObject;
    final fn = handle.getProperty('process'.toJS) as JSFunction?;
    fn?.callAsFunction(handle, stream.ptr);
  }

  bool isEmpty([OnlineStream? stream]) {
    final handle = ptr as JSObject;
    final fn = handle.getProperty('isEmpty'.toJS) as JSFunction?;
    if (fn == null) return true;
    final result = stream == null
        ? fn.callAsFunction(handle)
        : fn.callAsFunction(handle, stream.ptr);
    return (result as JSBoolean).toDart;
  }

  bool isDetected([OnlineStream? stream]) {
    final handle = ptr as JSObject;
    final fn = handle.getProperty('isDetected'.toJS) as JSFunction?;
    if (fn == null) return false;
    final result = stream == null
        ? fn.callAsFunction(handle)
        : fn.callAsFunction(handle, stream.ptr);
    return (result as JSBoolean).toDart;
  }

  void pop([OnlineStream? stream]) {
    final handle = ptr as JSObject;
    final fn = handle.getProperty('pop'.toJS) as JSFunction?;
    if (stream == null) {
      fn?.callAsFunction(handle);
    } else {
      fn?.callAsFunction(handle, stream.ptr);
    }
  }

  void clear([OnlineStream? stream]) {
    final handle = ptr as JSObject;
    final fn = handle.getProperty('clear'.toJS) as JSFunction?;
    if (stream == null) {
      fn?.callAsFunction(handle);
    } else {
      fn?.callAsFunction(handle, stream.ptr);
    }
  }

  SpeechSegment front([OnlineStream? stream]) {
    final handle = ptr as JSObject;
    final fn = handle.getProperty('front'.toJS) as JSFunction?;
    if (fn == null) return SpeechSegment(samples: Float32List(0), start: 0);

    final result = stream == null
        ? fn.callAsFunction(handle)
        : fn.callAsFunction(handle, stream.ptr);
    if (result == null) {
      return SpeechSegment(samples: Float32List(0), start: 0);
    }
    final object = result as JSObject;
    final samples =
        (object.getProperty('samples'.toJS) as JSFloat32Array).toDart;
    final start = _jsToInt(object.getProperty('start'.toJS));

    return SpeechSegment(samples: Float32List.fromList(samples), start: start);
  }

  SpeechSegment currentSegment(OnlineStream stream) {
    final handle = ptr as JSObject;
    final fn = handle.getProperty('currentSegment'.toJS) as JSFunction?;
    final result = fn?.callAsFunction(handle, stream.ptr);
    if (result == null) {
      return SpeechSegment(samples: Float32List(0), start: 0);
    }
    final object = result as JSObject;
    final samples =
        (object.getProperty('samples'.toJS) as JSFloat32Array).toDart;
    final start = _jsToInt(object.getProperty('start'.toJS));
    return SpeechSegment(samples: Float32List.fromList(samples), start: start);
  }

  void reset([OnlineStream? stream]) {
    final handle = ptr as JSObject;
    final fn = handle.getProperty('reset'.toJS) as JSFunction?;
    if (stream == null) {
      fn?.callAsFunction(handle);
    } else {
      fn?.callAsFunction(handle, stream.ptr);
    }
  }

  void flush([OnlineStream? stream]) {
    final handle = ptr as JSObject;
    final fn = handle.getProperty('flush'.toJS) as JSFunction?;
    if (stream == null) {
      fn?.callAsFunction(handle);
    } else {
      fn?.callAsFunction(handle, stream.ptr);
    }
  }

  /// Model sample rate, read from the loaded model.
  int get sampleRate {
    final handle = ptr as JSObject;
    final fn = handle.getProperty('getSampleRate'.toJS) as JSFunction?;
    final value = fn?.callAsFunction(handle);
    if (value is JSNumber) {
      return value.toDartInt;
    }
    throw StateError('getSampleRate() is not available on the VAD wrapper');
  }

  dynamic ptr;
  final VadModelConfig config;
  bool _freed = false;
}
