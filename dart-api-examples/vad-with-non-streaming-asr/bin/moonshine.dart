// Copyright (c)  2024  Xiaomi Corporation
// Decode audio with moonshine and Silero, TEN, or FireRed VAD.
// From vad-with-non-streaming-asr, run ./run-moonshine.sh ten.
// Replace ten with silero or fire-red to select another VAD model.
// See ../README.md for model downloads and usage.
import 'dart:io';
import 'dart:math';
import 'dart:typed_data';

import 'package:args/args.dart';
import 'package:sherpa_onnx/sherpa_onnx.dart' as sherpa_onnx;
import 'package:vad_with_non_streaming_asr/vad_config.dart';

void main(List<String> arguments) async {
  await sherpa_onnx.initBindingsAsync();

  final parser = ArgParser()
    ..addOption('silero-vad', help: 'Path to silero_vad.onnx')
    ..addOption('ten-vad', help: 'Path to ten-vad.onnx')
    ..addOption('fire-red-vad', help: 'Path to fire_red_vad.onnx')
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

  final vad = createVad(res);

  // create whisper recognizer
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
  final recognizer = sherpa_onnx.OfflineRecognizer(config);

  final waveData = sherpa_onnx.readWave(inputWav);
  final vadStream = vad.createStream();
  final sampleRate = vad.sampleRate;

  bool speechActive = false;
  void drainSegments() {
    final detected = vad.isDetected(vadStream);
    if (detected != speechActive) {
      print(detected ? 'Speech started' : 'Speech ended');
      speechActive = detected;
    }
    while (!vad.isEmpty(vadStream)) {
      final segment = vad.front(vadStream);
      final stream = recognizer.createStream();
      stream.acceptWaveform(samples: segment.samples, sampleRate: sampleRate);
      recognizer.decode(stream);
      final result = recognizer.getResult(stream);
      stream.free();
      final start = segment.start / sampleRate;
      final end = start + segment.samples.length / sampleRate;
      print(
          '${start.toStringAsFixed(3)} -- ${end.toStringAsFixed(3)}: ${result.text}');
      vad.pop(vadStream);
    }
  }

  final chunkSize = (0.2 * waveData.sampleRate).round();
  for (int start = 0; start < waveData.samples.length; start += chunkSize) {
    final end = min(start + chunkSize, waveData.samples.length);
    vadStream.acceptWaveform(
      samples: Float32List.sublistView(waveData.samples, start, end),
      sampleRate: waveData.sampleRate,
    );
    while (vad.isReady(vadStream)) {
      vad.process(vadStream);
      drainSegments();
    }
  }
  vad.flush(vadStream);
  while (vad.isReady(vadStream)) {
    vad.process(vadStream);
    drainSegments();
  }
  drainSegments();
  vadStream.free();
  vad.free();
  recognizer.free();
}
