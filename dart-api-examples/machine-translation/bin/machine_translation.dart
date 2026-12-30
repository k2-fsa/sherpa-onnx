// Copyright (c)  2026  Xiaomi Corporation
//
// Translate one English text into several target languages with a single
// VoxNexus MT translator and a single reused stream. Every decoded chunk is
// printed from the callback, then the combined translation, the completion
// status, and token and timing information.
//
// Before you run it, download the INT4 model:
//
//   curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/mt-models/sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
//   tar xvf sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
//   rm sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
//
// From this directory, ./run-machine-translation.sh does that and runs this
// example.
//
// Other model packages are listed at
// https://github.com/k2-fsa/sherpa-onnx/releases/tag/mt-models
//
// License: the model weights are not covered by sherpa-onnx's Apache-2.0
// license. They are governed by the VoxNexus MT Community License 1.0
// (https://huggingface.co/voxnexusai/VoxNexus-MT-0.6B/blob/main/LICENSE) and
// Google's Gemma Terms of Use (https://ai.google.dev/gemma/terms). Read the
// LICENSE, GEMMA_TERMS, and NOTICE files included in the model package before
// you use or redistribute the model. Keep the extracted files together,
// because the encoder and decoder read shared_weights.data from the directory
// that holds them.

import 'dart:io';

import 'package:args/args.dart';
import 'package:sherpa_onnx/sherpa_onnx.dart' as sherpa_onnx;

void main(List<String> arguments) async {
  await sherpa_onnx.initBindingsAsync();

  final parser = ArgParser()
    ..addOption('encoder', help: 'Path to the VoxNexus encoder ONNX model')
    ..addOption('decoder', help: 'Path to the VoxNexus decoder ONNX model')
    ..addOption('tokenizer', help: 'Path to the VoxNexus tokenizer.json')
    ..addOption('source-language',
        help: 'Source language tag', defaultsTo: 'en')
    ..addOption('target-language',
        help: 'Target language tags, separated by commas', defaultsTo: 'zh,de')
    ..addOption('num-threads', help: 'Number of threads', defaultsTo: '1')
    ..addOption('provider', help: 'Execution provider', defaultsTo: 'cpu')
    ..addOption('debug',
        help: 'true to print diagnostic information', defaultsTo: 'false')
    ..addOption('max-source-tokens',
        help: 'Maximum source tokens per chunk', defaultsTo: '64')
    ..addOption('max-new-tokens',
        help: 'Maximum generated tokens per chunk', defaultsTo: '128')
    ..addOption('split-text',
        help: 'true to split long source text into chunks', defaultsTo: 'true')
    ..addOption('cancel-after-first-chunk',
        help: 'true to return false from the chunk callback after the first '
            'chunk, which stops the translation',
        defaultsTo: 'false')
    ..addOption('text',
        help: 'Text to translate',
        defaultsTo: 'Most of us take life for granted. We know that one day '
            'we must die, but usually we picture that day as far in the '
            'future. When we are in buoyant health, death is all but '
            'unimaginable. We seldom think of it. The days stretch out in an '
            'endless vista. So we go about our petty tasks, hardly aware of '
            'our listless attitude toward life.');

  final res = parser.parse(arguments);
  if (res['encoder'] == null ||
      res['decoder'] == null ||
      res['tokenizer'] == null) {
    print(parser.usage);
    exit(1);
  }

  bool asBool(String name) => (res[name] as String).toLowerCase() == 'true';

  final modelConfig = sherpa_onnx.OfflineMachineTranslationModelConfig(
    voxnexus: sherpa_onnx.OfflineMachineTranslationVoxNexusModelConfig(
      encoder: res['encoder'] as String,
      decoder: res['decoder'] as String,
      tokenizer: res['tokenizer'] as String,
    ),
    numThreads: int.parse(res['num-threads'] as String),
    provider: res['provider'] as String,
    debug: asBool('debug'),
  );

  final config = sherpa_onnx.OfflineMachineTranslationConfig(
    model: modelConfig,
    sourceLanguage: res['source-language'] as String,
    targetLanguage: (res['target-language'] as String).split(',').first,
    maxSourceTokens: int.parse(res['max-source-tokens'] as String),
    maxNewTokens: int.parse(res['max-new-tokens'] as String),
    splitText: asBool('split-text'),
  );

  final cancelAfterFirstChunk = asBool('cancel-after-first-chunk');
  final sourceLanguage = config.sourceLanguage;
  final text = res['text'] as String;

  print('Loading the machine translation model...');
  final loadStopwatch = Stopwatch()..start();
  final translator = sherpa_onnx.OfflineMachineTranslation(config: config);
  print(
      'Model loaded in ${(loadStopwatch.elapsedMilliseconds / 1000).toStringAsFixed(3)} s');

  final stream = translator.createStream();

  for (final targetLanguage in (res['target-language'] as String).split(',')) {
    print('');
    print('===== $sourceLanguage -> $targetLanguage =====');

    stream.setSourceText(text);

    // Per-request options override the values in the config. They are the
    // documented way to translate into a different language pair on a stream
    // that is reused across requests.
    stream.setOption(key: 'source_language', value: sourceLanguage);
    stream.setOption(key: 'target_language', value: targetLanguage);
    if (!stream.hasOption('target_language')) {
      print('Failed to set the target_language stream option');
      exit(1);
    }

    var numChunks = 0;
    final stopwatch = Stopwatch()..start();
    translator.translateStream(stream, onChunk: (chunk, progress) {
      numChunks++;
      print('Chunk ${(progress * 100).toStringAsFixed(0)}% '
          '[${chunk.sourceBegin}:${chunk.sourceEnd}]');
      print('Source: ${chunk.sourceText}');
      print('Target: ${chunk.text}');
      print('Finish reason: ${chunk.finishReason}, '
          'token IDs: ${chunk.tokenIds.length}');
      // Returning false stops the translation before the next chunk.
      if (cancelAfterFirstChunk && numChunks == 1) {
        return false;
      }
      return true;
    });
    stopwatch.stop();
    final elapsed = stopwatch.elapsedMilliseconds / 1000;

    final result = translator.getResult(stream);
    if (result == null) {
      print('Failed to get the translation result');
      exit(1);
    }

    print('Source language: ${result.sourceLanguage}');
    print('Target language: ${result.targetLanguage}');
    print('Translation: ${result.text}');
    print('Complete: ${result.complete}');
    print('Cancelled: ${result.cancelled}');
    print('Chunks decoded: $numChunks');
    print('Input tokens: ${result.inputTokens}');
    print('Generated tokens: ${result.generatedTokens}');
    print('Translation time: ${elapsed.toStringAsFixed(3)} s');
    if (elapsed > 0) {
      print('Input/output tokens per second: '
          '${(result.inputTokens / elapsed).toStringAsFixed(2)} / '
          '${(result.generatedTokens / elapsed).toStringAsFixed(2)}');
    }

    if (result.error.isNotEmpty) {
      print('Error: ${result.error}');
      exit(1);
    }

    if (result.cancelled) {
      print('Translation was cancelled by the chunk callback');
      break;
    }

    if (!result.complete) {
      print('Translation did not complete for '
          '$sourceLanguage -> $targetLanguage');
      exit(1);
    }

    if (result.text.trim().isEmpty) {
      print('Translation returned empty text for '
          '$sourceLanguage -> $targetLanguage');
      exit(1);
    }
  }

  stream.free();
  translator.free();
}
