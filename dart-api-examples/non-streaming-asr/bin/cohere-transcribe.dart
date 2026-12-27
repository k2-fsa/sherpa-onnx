// Copyright (c)  2026  Xiaomi Corporation
//
// This example decodes an audio file with Cohere Transcribe v2 Nano.
// From non-streaming-asr, run ./run-cohere-transcribe.sh to download the model
// and run this example. Use --language auto for automatic language detection
// and --transcript-mode clean to remove fillers and repetitions.
// Model documentation:
// https://k2-fsa.github.io/sherpa/onnx/cohere_transcribe/index.html
//
// v2 supports explicit language codes or 'auto', and transcript modes
// 'verbatim' (default, preserving fillers and repetitions) and 'clean'.
// v1 requires an explicit language code and does not support transcript modes.
// usePunct and useItn are supported only by v1; omit them for v2.
import 'dart:io';

import 'package:args/args.dart';
import 'package:sherpa_onnx/sherpa_onnx.dart' as sherpa_onnx;

void main(List<String> arguments) async {
  await sherpa_onnx.initBindingsAsync();

  final parser = ArgParser()
    ..addOption('encoder', help: 'Path to the encoder model')
    ..addOption('decoder', help: 'Path to the decoder model')
    ..addOption('tokens', help: 'Path to tokens.txt')
    ..addOption('input-wav', help: 'Path to input.wav to transcribe')
    ..addOption('language',
        help: 'Language code (e.g., en or zh), or auto for v2 only',
        defaultsTo: 'en')
    ..addOption('transcript-mode',
        help: 'v2 only: verbatim preserves fillers and repetitions; clean removes them',
        allowed: ['verbatim', 'clean'],
        defaultsTo: 'verbatim');

  final res = parser.parse(arguments);
  if (res['encoder'] == null ||
      res['decoder'] == null ||
      res['tokens'] == null ||
      res['input-wav'] == null) {
    print(parser.usage);
    exit(1);
  }

  final encoder = res['encoder'] as String;
  final decoder = res['decoder'] as String;
  final tokens = res['tokens'] as String;
  final inputWav = res['input-wav'] as String;
  final language = res['language'] as String;
  final transcriptMode = res['transcript-mode'] as String;

  final cohereTranscribe = sherpa_onnx.OfflineCohereTranscribeModelConfig(
    encoder: encoder,
    decoder: decoder,
  );

  final modelConfig = sherpa_onnx.OfflineModelConfig(
    cohereTranscribe: cohereTranscribe,
    tokens: tokens,
    debug: true,
    numThreads: 1,
  );
  final config = sherpa_onnx.OfflineRecognizerConfig(model: modelConfig);
  final recognizer = sherpa_onnx.OfflineRecognizer(config);

  final waveData = sherpa_onnx.readWave(inputWav);
  final stream = recognizer.createStream();
  stream.setOption(key: 'language', value: language);
  stream.setOption(key: 'transcript_mode', value: transcriptMode);
  stream.acceptWaveform(
    samples: waveData.samples,
    sampleRate: waveData.sampleRate,
  );

  recognizer.decode(stream);

  final result = recognizer.getResult(stream);
  print(result.text);

  stream.free();
  recognizer.free();
}
