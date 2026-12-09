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
    // Mutate the caller's audio buffer immediately after acceptWaveform(); the
    // native side must copy audio synchronously before async decode runs.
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
  const finalText = recognizer.getResult(stream).text;
  return {partials, finalText};
}

async function testCreateAsyncRejections() {
  await assert.rejects(
      () => sherpa_onnx.OnlineRecognizer.createAsync(
          makeConfig(path.join(modelDir, 'does-not-exist'))),
      /Failed to create online recognizer/);

  await assert.rejects(
      () => sherpa_onnx.OnlineRecognizer.createAsync(null),
      TypeError);

  // Unsupported decodingMethod for Paraformer must reject cleanly instead of
  // calling _Exit(-1) inside the native constructor.
  await assert.rejects(
      () => sherpa_onnx.OnlineRecognizer.createAsync({
        modelConfig: {
          paraformer: {encoder: 'encoder.onnx', decoder: 'decoder.onnx'},
          tokens: 'tokens.txt',
        },
        decodingMethod: 'modified_beam_search',
        maxActivePaths: 4,
      }),
      /Unsupported decodingMethod/);

  // Transducer configs take precedence over leftover Paraformer/CTC fields in
  // native dispatch, so modified_beam_search must pass decoding validation and
  // fail only on missing model files.
  await assert.rejects(
      () => sherpa_onnx.OnlineRecognizer.createAsync({
        modelConfig: {
          transducer: {
            encoder: path.join(modelDir, 'missing-encoder.onnx'),
            decoder: path.join(modelDir, 'missing-decoder.onnx'),
            joiner: path.join(modelDir, 'missing-joiner.onnx'),
          },
          paraformer: {decoder: 'leftover-decoder.onnx'},
          nemoCtc: {model: 'leftover-ctc.onnx'},
          tokens: path.join(modelDir, 'missing-tokens.txt'),
        },
        decodingMethod: 'modified_beam_search',
        maxActivePaths: 4,
      }),
      /Failed to create online recognizer/);

  // RKNN dispatch selects zipformer2Ctc before kaldi, so graph-less
  // modified_beam_search rejects even with a leftover kaldi.modelDir.
  await assert.rejects(
      () => sherpa_onnx.OnlineRecognizer.createAsync({
        modelConfig: {
          provider: 'rknn',
          zipformer2Ctc: {model: 'ctc.rknn'},
          kaldi: {modelDir},
          tokens: 'tokens.txt',
        },
        decodingMethod: 'modified_beam_search',
        maxActivePaths: 4,
      }),
      /Unsupported decodingMethod/);

  // createAsync() must not invoke toJSON() before parsing the config.
  let toJsonCalled = false;
  const configWithToJson = makeConfig(modelDir);
  configWithToJson.toJSON = () => {
    toJsonCalled = true;
    configWithToJson.modelConfig.kaldi.modelDir = 'mutated-by-toJSON';
    return {};
  };
  const rec = await sherpa_onnx.OnlineRecognizer.createAsync(configWithToJson);
  assert.equal(toJsonCalled, false);
  assert.ok(rec instanceof sherpa_onnx.OnlineRecognizer);
}

async function testInvalidDecodeAsyncArgument(recognizer) {
  await assert.rejects(() => recognizer.decodeAsync(null), TypeError);
  await assert.rejects(() => recognizer.decodeAsync({}), TypeError);
}

async function testIncrementalParityAndEventLoop(wave) {
  let active = true;
  let ticks = 0;
  function scheduleTick() {
    if (!active) {
      return;
    }
    ticks += 1;
    setImmediate(scheduleTick);
  }
  setImmediate(scheduleTick);

  let recognizer;
  let incremental;
  try {
    recognizer =
        await sherpa_onnx.OnlineRecognizer.createAsync(makeConfig(modelDir));
    incremental = await decodeStreamIncrementally(recognizer, wave);
  } finally {
    active = false;
  }

  const syncRecognizer = new sherpa_onnx.OnlineRecognizer(makeConfig(modelDir));
  const expectedText = decodeSync(syncRecognizer, wave);
  assert.ok(expectedText.length > 0, 'expected non-empty sync transcript');
  assert.equal(incremental.finalText, expectedText);
  assert.ok(
      incremental.partials.length >= 1,
      'expected at least one partial result before inputFinished()');
  assert.ok(
      ticks >= 1,
      'expected event loop callbacks to run during async create/decode');

  return {recognizer, expectedText};
}

async function testSameStreamConcurrencyPolicy(recognizer, wave, expectedText) {
  const stream = recognizer.createStream();
  stream.acceptWaveform({sampleRate: wave.sampleRate, samples: wave.samples});
  stream.inputFinished();
  assert.equal(recognizer.isReady(stream), true);

  // Trigger all conflicting calls synchronously in the same event-loop turn
  // while `inFlight` is guaranteed still pending (OnOK/OnError cannot run
  // until the current turn yields).
  const inFlight = recognizer.decodeAsync(stream);
  const overlapping = recognizer.decodeAsync(stream);

  const silentChunk = new Float32Array(160);
  const conflictingOps = [
    ['acceptWaveform',
     () => stream.acceptWaveform(
         {sampleRate: wave.sampleRate, samples: silentChunk})],
    ['inputFinished', () => stream.inputFinished()],
    ['setOption', () => stream.setOption('beam', '13.0')],
    ['getOption', () => stream.getOption('beam')],
    ['hasOption', () => stream.hasOption('beam')],
    ['isReady', () => recognizer.isReady(stream)],
    ['isEndpoint', () => recognizer.isEndpoint(stream)],
    ['getResult', () => recognizer.getResult(stream)],
    ['reset', () => recognizer.reset(stream)],
    ['decode', () => recognizer.decode(stream)],
    ['decodeStreams', () => recognizer.decodeStreams([stream])],
  ];
  for (const [name, fn] of conflictingOps) {
    assert.throws(
        fn, /in flight/,
        `expected ${name}() to throw while decodeAsync is in flight`);
  }

  await assert.rejects(overlapping, /already in flight/);
  await inFlight;

  // A reentrant getter starting decodeAsync() during acceptWaveform() must
  // still hit the post-read busy guard.
  let reentrantDecode = null;
  assert.throws(() => {
    stream.acceptWaveform({
      get samples() {
        reentrantDecode = recognizer.decodeAsync(stream);
        return silentChunk;
      },
      sampleRate: wave.sampleRate,
    });
  }, /in flight/);
  assert.ok(reentrantDecode !== null);
  await reentrantDecode;

  // Stream must be usable again immediately after decodeAsync() settles.
  while (recognizer.isReady(stream)) {
    await recognizer.decodeAsync(stream);
  }
  assert.equal(recognizer.getResult(stream).text, expectedText);
}

async function testConcurrentStreamsOnSameRecognizer(
    recognizer, wave, expectedText) {
  const streamA = recognizer.createStream();
  const streamB = recognizer.createStream();
  streamA.acceptWaveform({sampleRate: wave.sampleRate, samples: wave.samples});
  streamA.inputFinished();
  streamB.acceptWaveform({sampleRate: wave.sampleRate, samples: wave.samples});
  streamB.inputFinished();

  async function drainAsync(stream) {
    while (recognizer.isReady(stream)) {
      await recognizer.decodeAsync(stream);
    }
    return recognizer.getResult(stream).text;
  }

  // Two distinct streams decoded concurrently through the same recognizer.
  const [textA, textB] =
      await Promise.all([drainAsync(streamA), drainAsync(streamB)]);
  assert.equal(textA, expectedText);
  assert.equal(textB, expectedText);

  // Mix an in-flight async decode on one stream with sync decode on another.
  const streamC = recognizer.createStream();
  const streamD = recognizer.createStream();
  streamC.acceptWaveform({sampleRate: wave.sampleRate, samples: wave.samples});
  streamC.inputFinished();
  streamD.acceptWaveform({sampleRate: wave.sampleRate, samples: wave.samples});
  streamD.inputFinished();

  const pendingC = recognizer.decodeAsync(streamC);
  while (recognizer.isReady(streamD)) {
    recognizer.decode(streamD);
  }
  await pendingC;
  while (recognizer.isReady(streamC)) {
    await recognizer.decodeAsync(streamC);
  }
  assert.equal(recognizer.getResult(streamC).text, expectedText);
  assert.equal(recognizer.getResult(streamD).text, expectedText);
}

async function testObjectLifetimeUnderGc(wave) {
  // Wrap decodePromise in a single-element array so awaiting the outer async
  // IIFE returns immediately once createAsync finishes and decodeAsync has
  // started, while local JS references to recognizer and stream are dropped.
  const [decodePromise] = await (async () => {
    let rec =
        await sherpa_onnx.OnlineRecognizer.createAsync(makeConfig(modelDir));
    let stream = rec.createStream();
    stream.acceptWaveform({sampleRate: wave.sampleRate, samples: wave.samples});
    stream.inputFinished();
    const pending = rec.decodeAsync(stream);
    rec = null;
    stream = null;
    return [pending];
  })();

  if (typeof global.gc === 'function') {
    for (let i = 0; i < 5; ++i) {
      global.gc();
      await new Promise((resolve) => setTimeout(resolve, 5));
    }
  }
  const result = await decodePromise;
  assert.equal(result, undefined);
}

async function testStreamOwnershipValidation(recognizer, wave) {
  const otherRecognizer =
      await sherpa_onnx.OnlineRecognizer.createAsync(makeConfig(modelDir));
  const foreignStream = otherRecognizer.createStream();
  foreignStream.acceptWaveform(
      {sampleRate: wave.sampleRate, samples: wave.samples});
  foreignStream.inputFinished();

  await assert.rejects(
      () => recognizer.decodeAsync(foreignStream),
      /does not belong/);
  assert.throws(() => recognizer.decode(foreignStream), /does not belong/);
  assert.throws(
      () => recognizer.decodeStreams([foreignStream]), /does not belong/);
  assert.throws(() => recognizer.isReady(foreignStream), /does not belong/);
  assert.throws(() => recognizer.isEndpoint(foreignStream), /does not belong/);
  assert.throws(() => recognizer.getResult(foreignStream), /does not belong/);
  assert.throws(() => recognizer.reset(foreignStream), /does not belong/);
}

async function testPerRecognizerQueueDoesNotStarveOtherRecognizer(
    recognizer, wave, expectedText) {
  const otherRecognizer =
      await sherpa_onnx.OnlineRecognizer.createAsync(makeConfig(modelDir));

  // Queue 5 streams on the first recognizer (exceeding the default 4-thread
  // libuv pool) while decoding on a second recognizer concurrently.
  const queuedStreams = [];
  for (let i = 0; i < 5; ++i) {
    const s = recognizer.createStream();
    s.acceptWaveform({sampleRate: wave.sampleRate, samples: wave.samples});
    s.inputFinished();
    queuedStreams.push(s);
  }
  const otherStream = otherRecognizer.createStream();
  otherStream.acceptWaveform(
      {sampleRate: wave.sampleRate, samples: wave.samples});
  otherStream.inputFinished();

  async function drain(rec, s) {
    while (rec.isReady(s)) {
      await rec.decodeAsync(s);
    }
    return rec.getResult(s).text;
  }

  const results = await Promise.all([
    ...queuedStreams.map((s) => drain(recognizer, s)),
    drain(otherRecognizer, otherStream),
  ]);
  for (const text of results) {
    assert.equal(text, expectedText);
  }
}

async function main() {
  const wavPath = path.join(modelDir, 'test_wavs', 'en.wav');
  const wave = sherpa_onnx.readWave(wavPath);

  await testCreateAsyncRejections();
  const {recognizer, expectedText} =
      await testIncrementalParityAndEventLoop(wave);
  await testInvalidDecodeAsyncArgument(recognizer);
  await testStreamOwnershipValidation(recognizer, wave);
  await testSameStreamConcurrencyPolicy(recognizer, wave, expectedText);
  await testConcurrentStreamsOnSameRecognizer(recognizer, wave, expectedText);
  await testPerRecognizerQueueDoesNotStarveOtherRecognizer(
      recognizer, wave, expectedText);
  await testObjectLifetimeUnderGc(wave);

  console.log('All async streaming ASR tests passed.');
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
