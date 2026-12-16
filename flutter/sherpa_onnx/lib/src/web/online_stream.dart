// Copyright (c)  2026  Xiaomi Corporation
// Web implementation of OnlineStream using dart:js_interop.
import 'dart:js_interop';
import 'dart:js_interop_unsafe';
import 'dart:typed_data';

/// Input stream for streaming APIs such as online ASR.
///
/// Obtain one from `OnlineRecognizer.createStream()`, append audio with
/// [acceptWaveform], call [inputFinished] when the recording ends, and call
/// [free] when the stream is no longer needed.
class OnlineStream {
  OnlineStream({required this.ptr});

  final dynamic ptr;
  bool _freed = false;

  /// Release the JS stream object and the buffer it keeps for input samples.
  void free() {
    if (_freed) return;
    final handle = ptr as JSObject;
    final freeFn = handle.getProperty('free'.toJS) as JSFunction?;
    freeFn?.callAsFunction(handle);
    _freed = true;
  }

  /// Append waveform samples to the stream.
  ///
  /// [samples] must contain mono floating-point PCM data normalized to
  /// `[-1, 1]`, recorded at [sampleRate]. The JS wrapper takes the sample rate
  /// first, unlike the native API: `acceptWaveform(sampleRate, samples)`.
  ///
  /// Only the samples inside [samples] are copied across the boundary, so a
  /// view into a longer recording sends that view alone.
  void acceptWaveform({required Float32List samples, required int sampleRate}) {
    final handle = ptr as JSObject;
    final acceptFn = handle.getProperty('acceptWaveform'.toJS) as JSFunction?;
    if (acceptFn == null) return;

    acceptFn.callAsFunction(handle, sampleRate.toJS, samples.toJS);
  }

  /// Mark the end of the audio for this stream.
  ///
  /// Call it after the last [acceptWaveform]; the recognizer can then decode
  /// the remaining frames.
  void inputFinished() {
    final handle = ptr as JSObject;
    final fn = handle.getProperty('inputFinished'.toJS) as JSFunction?;
    fn?.callAsFunction(handle);
  }

  /// Set a string option on the underlying stream, for example a decoding
  /// context or a language hint, depending on the model.
  void setOption({required String key, required String value}) {
    final handle = ptr as JSObject;
    final fn = handle.getProperty('setOption'.toJS) as JSFunction?;
    fn?.callAsFunction(handle, key.toJS, value.toJS);
  }

  /// Return the value of the option [key], or an empty string when the option
  /// is not set.
  String getOption({required String key}) {
    final handle = ptr as JSObject;
    final fn = handle.getProperty('getOption'.toJS) as JSFunction?;
    if (fn == null) return '';
    final result = fn.callAsFunction(handle, key.toJS);
    return (result as JSString?)?.toDart ?? '';
  }

  /// Return whether the underlying stream has the option [key].
  bool hasOption({required String key}) {
    final handle = ptr as JSObject;
    final fn = handle.getProperty('hasOption'.toJS) as JSFunction?;
    if (fn == null) return false;
    final result = fn.callAsFunction(handle, key.toJS);
    return (result as JSNumber?)?.toDartInt != 0;
  }
}
