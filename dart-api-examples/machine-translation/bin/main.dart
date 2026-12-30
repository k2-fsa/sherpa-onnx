// Copyright (c)  2026  Xiaomi Corporation
//
// This file shows how to use the Dart API for offline machine translation.
//
// Please download a model from
// https://github.com/k2-fsa/sherpa-onnx/releases/tag/mt-models
// ./run.sh does it for you.
//
// The model weights are not covered by the Apache-2.0 license of sherpa-onnx.
// They are subject to the VoxNexus MT Community License 1.0
// https://huggingface.co/voxnexusai/VoxNexus-MT-0.6B/blob/main/LICENSE
// and to the Gemma Terms of Use
// https://ai.google.dev/gemma/terms
// Read LICENSE, GEMMA_TERMS, and NOTICE in the model directory before you use
// or redistribute the model.
import 'dart:io';

import 'package:sherpa_onnx/sherpa_onnx.dart' as sherpa_onnx;

void main() {
  sherpa_onnx.initBindings();

  // The encoder and the decoder load shared_weights.data from the same
  // directory, so keep the files of the package together.
  final config = sherpa_onnx.OfflineMachineTranslationConfig(
    model: sherpa_onnx.OfflineMachineTranslationModelConfig(
      voxnexus: sherpa_onnx.OfflineMachineTranslationVoxNexusModelConfig(
        encoder: './sherpa-onnx-voxnexus-mt-0.6b-int4/encoder.onnx',
        decoder: './sherpa-onnx-voxnexus-mt-0.6b-int4/decoder.onnx',
        tokenizer: './sherpa-onnx-voxnexus-mt-0.6b-int4/tokenizer.json',
      ),
      numThreads: 2,
    ),
    sourceLanguage: 'en',
    targetLanguage: 'zh',
  );

  final translator = sherpa_onnx.OfflineMachineTranslation(config: config);
  final stream = translator.createStream();

  const text =
      'Most of us take life for granted. We know that one day we must die, but '
      'usually we picture that day as far in the future. When we are in '
      'buoyant health, death is all but unimaginable. We seldom think of it. '
      'The days stretch out in an endless vista. So we go about our petty '
      'tasks, hardly aware of our listless attitude toward life.';

  var ok = true;

  // Reuse the stream for two requests. The option overrides the target language
  // of the config.
  for (final targetLanguage in ['zh', 'it']) {
    stream.setSourceText(text);
    stream.setOption(key: 'target_language', value: targetLanguage);

    final stopwatch = Stopwatch()..start();
    final result = translator.translateStream(
      stream: stream,
      callback: (chunk, progress) {
        print('Progress: ${(progress * 100).toStringAsFixed(0)}%');
        print('  Source: ${chunk.sourceText}');
        print('  Target: ${chunk.text}');
        return 1; // Return 0 to stop before the next chunk
      },
    );
    stopwatch.stop();

    print('Languages: ${result.sourceLanguage} -> ${result.targetLanguage}');
    print('Translation: ${result.text}');
    print('Complete: ${result.complete}');
    print('Input tokens: ${result.inputTokens}');
    print('Generated tokens: ${result.generatedTokens}');
    print('Elapsed seconds: '
        '${(stopwatch.elapsedMilliseconds / 1000).toStringAsFixed(3)}');

    if (!result.complete || result.text.isEmpty) {
      print('Translation failed: ${result.error}');
      ok = false;
    }
  }

  stream.free();
  translator.free();

  if (!ok) {
    exit(1);
  }
}
