// Copyright (c)  2026  Xiaomi Corporation
//
// Load the model and decode in background isolates on native platforms.
import 'dart:async';
import 'dart:io';

import 'package:args/args.dart';
import 'package:sherpa_onnx/sherpa_onnx.dart' as sherpa_onnx;

Future<void> main(List<String> arguments) async {
  await sherpa_onnx.initBindingsAsync();

  final parser = ArgParser()
    ..addOption('preprocessor',
        help: 'Path to the moonshine preprocessor model')
    ..addOption('encoder', help: 'Path to the moonshine encoder model')
    ..addOption('uncached-decoder',
        help: 'Path to moonshine uncached decoder model')
    ..addOption('cached-decoder',
        help: 'Path to moonshine cached decoder model')
    ..addOption('tokens', help: 'Path to tokens.txt')
    ..addOption('input-wav', help: 'Path to input.wav to transcribe');

  final res = parser.parse(arguments);
  if (res['preprocessor'] == null ||
      res['encoder'] == null ||
      res['uncached-decoder'] == null ||
      res['cached-decoder'] == null ||
      res['tokens'] == null ||
      res['input-wav'] == null) {
    print(parser.usage);
    exit(1);
  }

  final preprocessor = res['preprocessor'] as String;
  final encoder = res['encoder'] as String;
  final uncachedDecoder = res['uncached-decoder'] as String;
  final cachedDecoder = res['cached-decoder'] as String;
  final tokens = res['tokens'] as String;
  final inputWav = res['input-wav'] as String;

  final moonshine = sherpa_onnx.OfflineMoonshineModelConfig(
    preprocessor: preprocessor,
    encoder: encoder,
    uncachedDecoder: uncachedDecoder,
    cachedDecoder: cachedDecoder,
  );

  final modelConfig = sherpa_onnx.OfflineModelConfig(
    moonshine: moonshine,
    tokens: tokens,
    debug: false,
    numThreads: 1,
  );
  final config = sherpa_onnx.OfflineRecognizerConfig(model: modelConfig);

  // Count callbacks on the main isolate separately for loading and decoding.
  var ticks = 0;
  final timer = Timer.periodic(
    const Duration(milliseconds: 10),
    (_) => ticks++,
  );
  final watch = Stopwatch()..start();
  try {
    final recognizer = await sherpa_onnx.OfflineRecognizer.createAsync(config);
    try {
      print('Model loaded in ${watch.elapsedMilliseconds} ms, '
          'main isolate timer ticked $ticks times');
      final wave = sherpa_onnx.readWave(inputWav);
      final stream = recognizer.createStream();
      try {
        stream.acceptWaveform(
            samples: wave.samples, sampleRate: wave.sampleRate);
        ticks = 0;
        watch.reset();
        await recognizer.decodeAsync(stream);
        print('Decoded in ${watch.elapsedMilliseconds} ms, '
            'main isolate timer ticked $ticks times');
        print(recognizer.getResult(stream).text);
      } finally {
        stream.free();
      }
    } finally {
      recognizer.free();
    }
  } finally {
    timer.cancel();
  }
}
