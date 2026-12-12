// Copyright (c)  2026  Xiaomi Corporation
//
// Same as vosk.dart, but creates the recognizer with
// OnlineRecognizer.createAsync() so the model loads in a background isolate
// and the main isolate keeps running.
import 'dart:async';
import 'dart:math';
import 'dart:typed_data';

import 'package:sherpa_onnx/sherpa_onnx.dart' as sherpa_onnx;

Future<void> main() async {
  await sherpa_onnx.initBindingsAsync();

  const modelDir = './vosk-model-small-en-us-0.15-onnx-int8';
  const wav = '$modelDir/test_wavs/en.wav';

  final config = sherpa_onnx.OnlineRecognizerConfig(
    model: sherpa_onnx.OnlineModelConfig(
      kaldi: const sherpa_onnx.KaldiModelConfig(modelDir: modelDir),
      tokens: '',
      numThreads: 1,
      debug: false,
    ),
  );

  // The main isolate is not blocked while the model loads, so this timer
  // keeps firing.
  var ticks = 0;
  final timer = Timer.periodic(
    const Duration(milliseconds: 10),
    (_) => ticks++,
  );
  final loadStart = DateTime.now();
  final sherpa_onnx.OnlineRecognizer recognizer;
  try {
    recognizer = await sherpa_onnx.OnlineRecognizer.createAsync(config);
  } finally {
    timer.cancel();
  }
  final loadMs = DateTime.now().difference(loadStart).inMilliseconds;
  print('Model loaded in $loadMs ms, main isolate timer ticked $ticks times');

  sherpa_onnx.OnlineStream? stream;
  try {
    final wave = sherpa_onnx.readWave(wav);
    if (wave.samples.isEmpty || wave.sampleRate <= 0) {
      throw Exception('Failed to read $wav');
    }
    stream = recognizer.createStream();
    final stopwatch = Stopwatch()..start();

    // Simulate streaming with 0.1-second chunks, including the last partial chunk.
    final chunkSize = wave.sampleRate ~/ 10;
    var last = '';
    for (var start = 0; start < wave.samples.length; start += chunkSize) {
      final end = min(start + chunkSize, wave.samples.length);
      stream.acceptWaveform(
        samples: Float32List.sublistView(wave.samples, start, end),
        sampleRate: wave.sampleRate,
      );
      while (recognizer.isReady(stream)) {
        recognizer.decode(stream);
      }
      final text = recognizer.getResult(stream).text;
      if (text.isNotEmpty && text != last) {
        print(text);
        last = text;
      }
    }

    stream.inputFinished();
    while (recognizer.isReady(stream)) {
      recognizer.decode(stream);
    }
    stopwatch.stop();

    print(recognizer.getResult(stream).text);
    final elapsed = stopwatch.elapsedMicroseconds / 1000000.0;
    final duration = wave.samples.length / wave.sampleRate;
    print('Elapsed seconds: ${elapsed.toStringAsFixed(3)}');
    print('Audio duration in seconds: ${duration.toStringAsFixed(3)}');
    print('RTF: ${elapsed.toStringAsFixed(3)}/${duration.toStringAsFixed(3)}'
        ' = ${(elapsed / duration).toStringAsFixed(3)}');
  } finally {
    stream?.free();
    recognizer.free();
  }
}
