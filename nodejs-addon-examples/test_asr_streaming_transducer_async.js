// Copyright (c)  2026  Mahmoud Segni
//
// Async (non-blocking) variant of ./test_asr_streaming_transducer.js:
// OnlineRecognizer.createAsync() loads the model off the JavaScript thread
// and recognizer.decodeAsync() decodes a chunk off the JavaScript thread,
// resolving with the current partial result.
const sherpa_onnx = require('sherpa-onnx-node');

// Please download test files from
// https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models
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
  }
};

const waveFilename =
    './sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/test_wavs/0.wav';

async function main() {
  const recognizer = await sherpa_onnx.OnlineRecognizer.createAsync(config);
  console.log('Started');
  let start = Date.now();
  const stream = recognizer.createStream();
  const wave = sherpa_onnx.readWave(waveFilename);

  // Feed the audio in chunks, as a real-time streaming app would.
  const chunkSize = Math.floor(0.3 * wave.sampleRate);
  let lastResult;
  for (let offset = 0; offset < wave.samples.length; offset += chunkSize) {
    const chunk = wave.samples.subarray(offset, offset + chunkSize);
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
  let stop = Date.now();
  console.log('Done');

  const elapsed_seconds = (stop - start) / 1000;
  const duration = wave.samples.length / wave.sampleRate;
  const real_time_factor = elapsed_seconds / duration;
  console.log('Wave duration', duration.toFixed(3), 'seconds');
  console.log('Elapsed', elapsed_seconds.toFixed(3), 'seconds');
  console.log(
      `RTF = ${elapsed_seconds.toFixed(3)}/${duration.toFixed(3)} =`,
      real_time_factor.toFixed(3));
  console.log(waveFilename);
  console.log('result\n', lastResult);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
