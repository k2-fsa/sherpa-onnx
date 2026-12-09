// Copyright (c)  2026  Mahmoud Segni
// Test for OnlineRecognizer.createAsync() and decodeAsync() (issue #4440).
//
// Please download test files from
// https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models
const assert = require('assert');
const sherpa_onnx = require('../lib/sherpa-onnx.js');

const config = {
  'featConfig': {
    'sampleRate': 16000,
    'featureDim': 80,
  },
  'modelConfig': {
    'transducer': {
      'encoder':
          './sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/encoder-epoch-99-avg-1.onnx',
      'decoder':
          './sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/decoder-epoch-99-avg-1.onnx',
      'joiner':
          './sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/joiner-epoch-99-avg-1.onnx',
    },
    'tokens':
        './sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/tokens.txt',
    'numThreads': 2,
    'provider': 'cpu',
    'debug': 1,
    'modelType': 'zipformer',
  }
};

const waveFilename =
    './sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/test_wavs/0.wav';

async function main() {
  const recognizer = await sherpa_onnx.OnlineRecognizer.createAsync(config);
  console.log('createAsync: recognizer created without blocking the event loop');

  const stream = recognizer.createStream();
  const wave = sherpa_onnx.readWave(waveFilename);

  // Feed the audio in chunks, as a real-time streaming app would.
  const chunkSize = Math.floor(0.3 * wave.sampleRate);
  let lastResult = null;
  for (let start = 0; start < wave.samples.length; start += chunkSize) {
    const chunk = wave.samples.subarray(start, start + chunkSize);
    stream.acceptWaveform({samples: chunk, sampleRate: wave.sampleRate});

    while (recognizer.isReady(stream)) {
      lastResult = await recognizer.decodeAsync(stream);
    }
  }

  const tailPadding = new Float32Array(wave.sampleRate * 0.4);
  stream.acceptWaveform({samples: tailPadding, sampleRate: wave.sampleRate});
  stream.inputFinished();

  while (recognizer.isReady(stream)) {
    lastResult = await recognizer.decodeAsync(stream);
  }

  const finalResult = recognizer.getResult(stream);
  console.log('decodeAsync final text:', lastResult.text);
  console.log('getResult final text:', finalResult.text);
  assert.strictEqual(lastResult.text, finalResult.text);
  assert.ok(finalResult.text.length > 0, 'expected non-empty transcription');

  // Overlapping decodeAsync calls must be rejected, not run concurrently.
  const secondStream = recognizer.createStream();
  secondStream.acceptWaveform(
      {samples: wave.samples, sampleRate: wave.sampleRate});
  assert.ok(recognizer.isReady(secondStream));

  const first = recognizer.decodeAsync(secondStream);
  // Attach the rejection handler immediately; otherwise the rejected
  // promise fires unhandledRejection before assert.rejects() runs.
  const secondCheck =
      assert.rejects(recognizer.decodeAsync(secondStream), /already in flight/);
  await first;
  await secondCheck;
  console.log('overlapping decodeAsync: second call rejected as expected');

  // Sync path still works after the async additions.
  const syncRecognizer = new sherpa_onnx.OnlineRecognizer(config);
  const syncStream = syncRecognizer.createStream();
  syncStream.acceptWaveform(
      {samples: wave.samples, sampleRate: wave.sampleRate});
  syncStream.acceptWaveform({samples: tailPadding, sampleRate: wave.sampleRate});
  syncStream.inputFinished();
  while (syncRecognizer.isReady(syncStream)) {
    syncRecognizer.decode(syncStream);
  }
  const syncResult = syncRecognizer.getResult(syncStream);
  assert.strictEqual(syncResult.text, finalResult.text);
  console.log('sync path unchanged:', syncResult.text);

  console.log('PASSED');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
