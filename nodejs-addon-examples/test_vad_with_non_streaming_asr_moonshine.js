// Copyright (c)  2023-2024  Xiaomi Corporation (authors: Fangjun Kuang)
//
// Segment Obama.wav with VAD and transcribe each speech segment with Moonshine.
//
// Run from nodejs-addon-examples:
//   npm install
//   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-moonshine-tiny-en-int8.tar.bz2
//   tar xvf sherpa-onnx-moonshine-tiny-en-int8.tar.bz2
//   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/Obama.wav
//   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
//   node ./test_vad_with_non_streaming_asr_moonshine.js
//
// To use TEN VAD or FireRed VAD, replace silero_vad.onnx with ten-vad.onnx
// or fire_red_vad.onnx from the same release. Keep only the intended VAD
// model in the current directory. Prints timestamps and recognized text.

const fs = require('fs');
const sherpa_onnx = require('sherpa-onnx-node');

function createRecognizer() {
  // Please download test files from
  // https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models
  const config = {
    'featConfig': {
      'sampleRate': 16000,
      'featureDim': 80,
    },
    'modelConfig': {
      'moonshine': {
        'preprocessor': './sherpa-onnx-moonshine-tiny-en-int8/preprocess.onnx',
        'encoder': './sherpa-onnx-moonshine-tiny-en-int8/encode.int8.onnx',
        'uncachedDecoder':
            './sherpa-onnx-moonshine-tiny-en-int8/uncached_decode.int8.onnx',
        'cachedDecoder':
            './sherpa-onnx-moonshine-tiny-en-int8/cached_decode.int8.onnx',
      },
      'tokens': './sherpa-onnx-moonshine-tiny-en-int8/tokens.txt',
      'numThreads': 2,
      'provider': 'cpu',
      'debug': 1,
    }
  };

  return new sherpa_onnx.OfflineRecognizer(config);
}

function createVad() {
  // Download one of the following VAD models:
  // https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
  // https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx
  // https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx
  let model;
  if (fs.existsSync('./silero_vad.onnx')) {
    model = 'silero';
  } else if (fs.existsSync('./ten-vad.onnx')) {
    model = 'ten';
  } else if (fs.existsSync('./fire_red_vad.onnx')) {
    model = 'fire-red';
  } else {
    throw new Error(
        'Please provide silero_vad.onnx, ten-vad.onnx, or fire_red_vad.onnx');
  }
  console.log(`Using ${model} VAD`);
  const config = {
    sileroVad: {
      model: model === 'silero' ? './silero_vad.onnx' : '',
      threshold: 0.5,
      minSpeechDuration: 0.25,
      minSilenceDuration: 0.5,
      maxSpeechDuration: 5,
    },
    tenVad: {
      model: model === 'ten' ? './ten-vad.onnx' : '',
      threshold: 0.5,
      minSpeechDuration: 0.25,
      minSilenceDuration: 0.5,
      maxSpeechDuration: 5,
    },
    fireRedVad: {
      model: model === 'fire-red' ? './fire_red_vad.onnx' : '',
      threshold: 0.5,
      minSpeechDuration: 0.25,
      minSilenceDuration: 0.5,
      maxSpeechDuration: 5,
    },
    debug: true,
    numThreads: 1,
  };

  const bufferSizeInSeconds = 60;
  return new sherpa_onnx.Vad(config, bufferSizeInSeconds);
}

const recognizer = createRecognizer();
const vad = createVad();
const vadStream = vad.createStream();

// please download ./Obama.wav from
// https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models
const waveFilename = './Obama.wav';
const wave = sherpa_onnx.readWave(waveFilename);

console.log('Started');
let start = Date.now();

// Feed 0.2-second chunks; the final chunk may be shorter. The stream handles
// VAD model windowing internally and resamples input as needed.
const chunkSize = Math.max(1, Math.floor(0.2 * wave.sampleRate));
let offset = 0;
let inputFinished = false;
while (!inputFinished) {
  if (offset < wave.samples.length) {
    const end = Math.min(offset + chunkSize, wave.samples.length);
    const chunk = wave.samples.subarray(offset, end);
    vadStream.acceptWaveform({samples: chunk, sampleRate: wave.sampleRate});
    offset = end;
  } else {
    vad.flush(vadStream);
    inputFinished = true;
  }

  while (vad.isReady(vadStream) || !vad.isEmpty(vadStream)) {
    if (vad.isReady(vadStream)) {
      vad.process(vadStream);
    }
    while (!vad.isEmpty(vadStream)) {
      const segment = vad.front(vadStream);
      vad.pop(vadStream);

      let start_time = segment.start / vad.sampleRate();
      let end_time = start_time + segment.samples.length / vad.sampleRate();

      start_time = start_time.toFixed(2);
      end_time = end_time.toFixed(2);

      const stream = recognizer.createStream();
      stream.acceptWaveform(
          {samples: segment.samples, sampleRate: vad.sampleRate()});

      recognizer.decode(stream);
      const r = recognizer.getResult(stream);
      if (r.text.length > 0) {
        const text = r.text.toLowerCase().trim();
        console.log(`${start_time} -- ${end_time}: ${text}`);
      }
    }
  }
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
