// Copyright (c)  2026  TranHoaiPhu
const assert = require('assert').strict;
const path = require('path');

const moduleArg = process.argv[2];
const modelDir =
    process.argv[3] || './vosk-model-small-en-us-0.15-onnx-int8';

const resolvedModule = moduleArg
    ? require.resolve(moduleArg, {paths: [process.cwd(), __dirname]})
    : path.resolve(__dirname, '../lib/sherpa-onnx.js');
const sherpa_onnx = require(resolvedModule);

function makeConfig(dir) {
  return {
    modelConfig: {
      kaldi: {modelDir: dir},
      numThreads: 1,
      provider: 'cpu',
      debug: 0,
    },
  };
}

function decodeSync(recognizer, wave) {
  const stream = recognizer.createStream();
  stream.acceptWaveform({sampleRate: wave.sampleRate, samples: wave.samples});
  stream.inputFinished();
  while (recognizer.isReady(stream)) {
    recognizer.decode(stream);
  }
  return recognizer.getResult(stream).text;
}

async function decodeStreamIncrementally(recognizer, wave) {
  const stream = recognizer.createStream();
  const chunkSize = Math.max(1, Math.floor(wave.sampleRate * 0.2));
  const scratch = new Float32Array(chunkSize);
  const partials = [];
  let lastText = '';

  for (let offset = 0; offset < wave.samples.length; offset += chunkSize) {
    const end = Math.min(offset + chunkSize, wave.samples.length);
    const len = end - offset;
    const view = len === chunkSize ? scratch : scratch.subarray(0, len);
    view.set(wave.samples.subarray(offset, end));

    stream.acceptWaveform({sampleRate: wave.sampleRate, samples: view});
    // Mutate caller buffer immediately to verify acceptWaveform copied it.
    view.fill(Number.NaN);

    while (recognizer.isReady(stream)) {
      await recognizer.decodeAsync(stream);
    }
    const text = recognizer.getResult(stream).text;
    if (text && text !== lastText) {
      partials.push(text);
      lastText = text;
    }
  }

  stream.inputFinished();
  while (recognizer.isReady(stream)) {
    await recognizer.decodeAsync(stream);
  }
  return {text: recognizer.getResult(stream).text, partials};
}

async function main() {
  const config = makeConfig(modelDir);
  const waveFilename = path.join(modelDir, 'test_wavs/en.wav');
  const wave = sherpa_onnx.readWave(waveFilename);

  const syncRecognizer = new sherpa_onnx.OnlineRecognizer(config);
  const expectedText = decodeSync(syncRecognizer, wave);
  assert.ok(expectedText.length > 0, 'Expected non-empty sync transcript');

  // 1. Async creation keeps the event loop alive and matches sync decoding.
  let createTicks = 0;
  const createTimer = setInterval(() => {
    createTicks += 1;
  }, 5);
  let asyncRecognizer;
  try {
    asyncRecognizer = await sherpa_onnx.OnlineRecognizer.createAsync(config);
  } finally {
    clearInterval(createTimer);
  }
  assert.ok(asyncRecognizer instanceof sherpa_onnx.OnlineRecognizer);
  assert.ok(createTicks > 0, 'Expected event loop ticks during createAsync');

  // 2. Incremental async decoding matches sync output and emits partials.
  let decodeTicks = 0;
  const decodeTimer = setInterval(() => {
    decodeTicks += 1;
  }, 5);
  let incResult;
  try {
    incResult = await decodeStreamIncrementally(asyncRecognizer, wave);
  } finally {
    clearInterval(decodeTimer);
  }
  assert.equal(incResult.text, expectedText);
  assert.ok(incResult.partials.length > 0, 'Expected partial results');
  assert.ok(decodeTicks > 0, 'Expected event loop ticks during decodeAsync');

  // 3. Multiple independent streams decoded concurrently on one recognizer.
  const concurrentResults = await Promise.all([
    decodeStreamIncrementally(asyncRecognizer, wave),
    decodeStreamIncrementally(asyncRecognizer, wave),
  ]);
  for (const r of concurrentResults) {
    assert.equal(r.text, expectedText);
  }

  // 4. Invalid configs and arguments reject cleanly.
  await assert.rejects(
      () => sherpa_onnx.OnlineRecognizer.createAsync(
          makeConfig(path.join(modelDir, 'non-existent-model-dir'))),
      /Failed to create online recognizer/);
  await assert.rejects(
      () => sherpa_onnx.OnlineRecognizer.createAsync(null), TypeError);
  await assert.rejects(() => asyncRecognizer.decodeAsync(null), TypeError);
  await assert.rejects(
      () => asyncRecognizer.decodeAsync({handle: null}), TypeError);

  // 5. GC lifetime safety while decodeAsync is in flight.
  if (typeof global.gc === 'function') {
    let tempRecognizer = await sherpa_onnx.OnlineRecognizer.createAsync(config);
    let tempStream = tempRecognizer.createStream();
    tempStream.acceptWaveform({
      sampleRate: wave.sampleRate,
      samples: wave.samples,
    });
    tempStream.inputFinished();
    const pending = tempRecognizer.decodeAsync(tempStream);
    tempStream = null;
    tempRecognizer = null;
    global.gc();
    await pending;
  }

  console.log('test_asr_streaming_async passed');
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
