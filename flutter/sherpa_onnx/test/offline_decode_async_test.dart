// Run with dart run test/offline_decode_async_test.dart. No model is needed.
import 'dart:async';
import 'dart:ffi';
import 'dart:typed_data';

import 'package:sherpa_onnx/sherpa_onnx.dart';
import 'package:sherpa_onnx/src/offline_stream.dart' show runOfflineDecode;
import 'package:sherpa_onnx/src/sherpa_onnx_bindings.dart';

Future<void> expectStateError(FutureOr<void> Function() action) async {
  try {
    await action();
  } on StateError {
    return;
  }
  throw Exception('Expected a StateError');
}

Future<void> main() async {
  // Opaque handles only. Never pass these addresses to the native library.
  const config = OfflineRecognizerConfig(model: OfflineModelConfig(tokens: ''));
  final recognizer = OfflineRecognizer.fromPtr(
    ptr: Pointer.fromAddress(1),
    config: config,
  );
  final stream = OfflineStream(ptr: Pointer.fromAddress(2));
  final alias = OfflineStream(ptr: stream.ptr);
  var streamsFreed = 0;
  var recognizersFreed = 0;
  SherpaOnnxBindings.destroyOfflineStream = (_) => streamsFreed++;
  SherpaOnnxBindings.destroyOfflineRecognizer = (_) => recognizersFreed++;
  SherpaOnnxBindings.acceptWaveformOffline = (_, __, ___, ____) {};
  SherpaOnnxBindings.decodeOfflineStream = (_, __) {};
  SherpaOnnxBindings.offlineRecognizerSetConfig = (_, __) {};
  SherpaOnnxBindings.getOfflineStreamResultAsJson = (_) => nullptr;

  final samples = Float32List(16);
  void feed() => stream.acceptWaveform(samples: samples, sampleRate: 16000);
  final ptr = recognizer.ptr;
  Future<void> decode() => runOfflineDecode(ptr, stream, (_, __) async {});

  await expectStateError(decode);
  feed();
  final done = Completer<void>();
  final pending = runOfflineDecode(ptr, stream, (_, __) => done.future);
  await expectStateError(decode);
  await expectStateError(() => recognizer.decode(stream));
  await expectStateError(() => recognizer.getResult(stream));
  await expectStateError(() => recognizer.setConfig(config));
  await expectStateError(feed);
  await expectStateError(recognizer.free);
  await expectStateError(stream.free);
  await expectStateError(alias.free);

  // A failed worker must release both handles without destroying them.
  final failure = expectStateError(() => pending);
  done.completeError(StateError('Worker failed'));
  await failure;
  await decode();
  recognizer.decode(stream);
  stream.free();
  stream.free();
  await expectStateError(decode);
  recognizer.free();
  recognizer.free();
  if (streamsFreed != 1 || recognizersFreed != 1) {
    throw Exception('Expected each handle to be freed exactly once');
  }
}
