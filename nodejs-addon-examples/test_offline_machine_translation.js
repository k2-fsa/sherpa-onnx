// Copyright (c)  2026  Darshith
//
// Offline machine translation with the Node addon API.
//
// Download and extract the INT4 model before running this example:
//
//   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/mt-models/sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
//   tar xvf sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
//   rm sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
//   node ./test_offline_machine_translation.js
//
// Other model packages are listed at
// https://github.com/k2-fsa/sherpa-onnx/releases/tag/mt-models
//
// The model weights are not covered by the Apache-2.0 license of sherpa-onnx.
// They are governed by the VoxNexus MT Community License 1.0
// (https://huggingface.co/voxnexusai/VoxNexus-MT-0.6B/blob/main/LICENSE) and
// Google's Gemma Terms of Use (https://ai.google.dev/gemma/terms). Read the
// LICENSE, GEMMA_TERMS, and NOTICE files in the model directory before using
// or redistributing the model. Keep the extracted files together because the
// encoder and decoder read shared_weights.data from the model directory.

const fs = require('fs');
const path = require('path');

const sherpa_onnx = require('sherpa-onnx-node');

function createTranslator() {
  const modelDir = './sherpa-onnx-voxnexus-mt-0.6b-int4';
  const encoder = path.join(modelDir, 'encoder.onnx');
  const decoder = path.join(modelDir, 'decoder.onnx');
  const tokenizer = path.join(modelDir, 'tokenizer.json');

  for (const f of [encoder, decoder, tokenizer]) {
    if (!fs.existsSync(f)) {
      throw new Error(`Model file does not exist: ${f}`);
    }
  }

  const config = {
    model: {
      voxnexus: {
        encoder,
        decoder,
        tokenizer,
      },
      numThreads: 1,
      provider: 'cpu',
      debug: false,
    },
    sourceLanguage: 'en',
    // Default target. Each request below overrides it with a stream option.
    targetLanguage: 'zh',
  };

  console.log('Loading the machine translation model...');
  const start = Date.now();
  const translator = new sherpa_onnx.OfflineMachineTranslation(config);
  console.log(`Model loaded in ${((Date.now() - start) / 1000).toFixed(3)} s`);

  return translator;
}

function translate(
    translator, stream, sourceText, sourceLanguage, targetLanguage) {
  console.log(`\n===== ${sourceLanguage} -> ${targetLanguage} =====`);

  stream.setSourceText(sourceText);
  stream.setOption('source_language', sourceLanguage);
  stream.setOption('target_language', targetLanguage);

  const start = Date.now();
  const result = translator.translateStream(stream, (chunk, progress) => {
    console.log(`Chunk ${(progress * 100).toFixed(0)}% [${chunk.sourceBegin}:${
        chunk.sourceEnd}]`);
    console.log(`Source: ${chunk.sourceText}`);
    console.log(`Target: ${chunk.text}`);
    console.log(`Finish reason: ${chunk.finishReason}, token IDs: ${
        chunk.tokenIds.length}`);

    // Return false to stop translation.
    return true;
  });
  const elapsed = (Date.now() - start) / 1000;

  console.log(`Source language: ${result.sourceLanguage}`);
  console.log(`Target language: ${result.targetLanguage}`);
  console.log(`Translation: ${result.text}`);
  console.log(`Complete: ${result.complete}`);
  console.log(`Cancelled: ${result.cancelled}`);
  console.log(`Input tokens: ${result.inputTokens}`);
  console.log(`Generated tokens: ${result.generatedTokens}`);
  console.log(`Translation time: ${elapsed.toFixed(3)} s`);
  if (elapsed > 0) {
    console.log(`Input/output tokens per second: ${
        (result.inputTokens / elapsed).toFixed(2)} / ${
        (result.generatedTokens / elapsed).toFixed(2)}`);
  }

  if (result.error) {
    throw new Error(`Translation error: ${result.error}`);
  }

  if (!result.complete || result.cancelled) {
    throw new Error(`Translation did not complete for ${sourceLanguage} -> ${
        targetLanguage}`);
  }

  if (result.text.trim() === '') {
    throw new Error(`Translation returned empty text for ${sourceLanguage} -> ${
        targetLanguage}`);
  }

  return result;
}

function main() {
  const translator = createTranslator();
  const stream = translator.createStream();

  const sourceLanguage = 'en';
  const targetLanguages = ['zh', 'de', 'fr', 'ja'];
  const sourceText =
      'Most of us take life for granted. We know that one day we must die, ' +
      'but usually we picture that day as far in the future. When we are in ' +
      'buoyant health, death is all but unimaginable. We seldom think of it. ' +
      'The days stretch out in an endless vista. So we go about our petty ' +
      'tasks, hardly aware of our listless attitude toward life.';

  for (const targetLanguage of targetLanguages) {
    translate(translator, stream, sourceText, sourceLanguage, targetLanguage);
  }
}

main();
