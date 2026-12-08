// Copyright (c)  2026  Xiaomi Corporation
const sherpa_onnx = require('sherpa-onnx-node');

// Download and extract the exported Vosk ONNX model before running:
// wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/vosk-model-small-en-us-0.15-onnx-int8.zip
// unzip vosk-model-small-en-us-0.15-onnx-int8.zip
const config = {
  modelConfig: {
    kaldi: {modelDir: './vosk-model-small-en-us-0.15-onnx-int8'},
    numThreads: 2,
    provider: 'cpu',
    debug: 1,
  },
  enableEndpoint: false,
};

const waveFilename = './vosk-model-small-en-us-0.15-onnx-int8/test_wavs/en.wav';
const recognizer = new sherpa_onnx.OnlineRecognizer(config);
console.log('Started');
let start = Date.now();
const stream = recognizer.createStream();
const wave = sherpa_onnx.readWave(waveFilename);
// Simulate streaming using 0.2-second chunks at the input sample rate.
const chunkSize = Math.max(1, Math.floor(wave.sampleRate * 0.2));
for (let offset = 0; offset < wave.samples.length; offset += chunkSize) {
  stream.acceptWaveform({
    sampleRate: wave.sampleRate,
    samples: wave.samples.subarray(offset, offset + chunkSize),
  });
  while (recognizer.isReady(stream)) {
    recognizer.decode(stream);
  }
  console.log(recognizer.getResult(stream).text);
}

// Flush the final chunk without adding silence padding.
stream.inputFinished();
while (recognizer.isReady(stream)) {
  recognizer.decode(stream);
}
const result = recognizer.getResult(stream);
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
console.log('result\n', result);
