// Copyright (c)  2024  Xiaomi Corporation
import 'dart:io';
import 'dart:typed_data';

import 'package:args/args.dart';
import 'package:sherpa_onnx/sherpa_onnx.dart' as sherpa_onnx;

void main(List<String> arguments) async {
  await sherpa_onnx.initBindingsAsync();

  final parser = ArgParser()
    ..addOption('model', help: 'Path to the ONNX model')
    ..addOption('tokens', help: 'Path to tokens.txt')
    ..addOption('lexicon', help: 'Path to lexicon file')
    ..addOption(
      'rule-fsts',
      help: 'Path to rule.fst files, separated by comma',
      defaultsTo: '',
    )
    ..addOption('text', help: 'Text to generate TTS for')
    ..addOption('output-wav', help: 'Filename to save the generated audio')
    ..addOption('speed', help: 'Speech speed', defaultsTo: '1.0')
    ..addOption(
      'sid',
      help: 'Speaker ID to select. Used only for multi-speaker TTS',
      defaultsTo: '0',
    );
  final res = parser.parse(arguments);
  if (res['model'] == null ||
      res['tokens'] == null ||
      res['lexicon'] == null ||
      res['output-wav'] == null ||
      res['text'] == null) {
    print(parser.usage);
    exit(1);
  }
  final model = res['model'] as String;
  final tokens = res['tokens'] as String;
  final lexicon = res['lexicon'] as String;
  final ruleFsts = res['rule-fsts'] as String;
  final text = res['text'] as String;
  final outputWav = res['output-wav'] as String;
  var speed = double.tryParse(res['speed'] as String) ?? 1.0;
  final sid = int.tryParse(res['sid'] as String) ?? 0;

  if (speed == 0) {
    speed = 1.0;
  }

  final vits = sherpa_onnx.OfflineTtsVitsModelConfig(
    model: model,
    tokens: tokens,
    lexicon: lexicon,
  );

  final modelConfig = sherpa_onnx.OfflineTtsModelConfig(
    vits: vits,
    numThreads: 1,
    debug: true,
  );
  final config = sherpa_onnx.OfflineTtsConfig(
    model: modelConfig,
    ruleFsts: ruleFsts,
    maxNumSentences: 1,
  );

  final tts = sherpa_onnx.OfflineTts(config);
  final sherpa_onnx.GeneratedAudio audio;
  try {
    final genConfig = sherpa_onnx.OfflineTtsGenerationConfig(
      sid: sid,
      speed: speed,
      silenceScale: 0.2,
    );
    audio = tts.generateWithConfig(
        text: text,
        config: genConfig,
        onProgress: (Float32List samples, double progress) {
          print('${samples.length} samples received');
          // You can play samples in a separate thread/isolate

          // 1 means to continue
          // 0 means to stop
          return 1;
        });
  } finally {
    tts.free();
  }

  if (audio.samples.isEmpty || audio.sampleRate <= 0) {
    stderr.writeln('Failed to generate audio');
    exit(1);
  }

  final ok = sherpa_onnx.writeWave(
    filename: outputWav,
    samples: audio.samples,
    sampleRate: audio.sampleRate,
  );
  if (!ok) {
    stderr.writeln('Failed to save $outputWav');
    exit(1);
  }
  print('Saved to $outputWav');
}
