// Copyright (c)  2026  Xiaomi Corporation
// Web wrapper for the JavaScript OnlineStream object.
import 'dart:js_interop';
import 'dart:js_interop_unsafe';
import 'dart:typed_data';

/// Input stream for online ASR, keyword spotting, and VAD.
class OnlineStream {
  OnlineStream({required this.ptr});

  void free() {
    final handle = ptr as JSObject;
    final fn = handle.getProperty('free'.toJS) as JSFunction?;
    fn?.callAsFunction(handle);
  }

  void acceptWaveform(
      {required Float32List samples, required int sampleRate}) {
    final handle = ptr as JSObject;
    final fn = handle.getProperty('acceptWaveform'.toJS) as JSFunction?;
    fn?.callAsFunction(handle, sampleRate.toJS, samples.toJS);
  }

  void inputFinished() {
    final handle = ptr as JSObject;
    final fn = handle.getProperty('inputFinished'.toJS) as JSFunction?;
    fn?.callAsFunction(handle);
  }

  void setOption({required String key, required String value}) {
    final handle = ptr as JSObject;
    final fn = handle.getProperty('setOption'.toJS) as JSFunction?;
    fn?.callAsFunction(handle, key.toJS, value.toJS);
  }

  String getOption({required String key}) {
    final handle = ptr as JSObject;
    final fn = handle.getProperty('getOption'.toJS) as JSFunction?;
    final value = fn?.callAsFunction(handle, key.toJS);
    return value is JSString ? value.toDart : '';
  }

  bool hasOption({required String key}) {
    final handle = ptr as JSObject;
    final fn = handle.getProperty('hasOption'.toJS) as JSFunction?;
    final value = fn?.callAsFunction(handle, key.toJS);
    return value is JSNumber && value.toDartInt != 0;
  }

  dynamic ptr;
}
