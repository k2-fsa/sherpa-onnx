// Copyright (c)  2026  Xiaomi Corporation
//
// Download and extract the exported Vosk ONNX model before running:
// wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/vosk-model-small-en-us-0.15-onnx-int8.zip
// unzip vosk-model-small-en-us-0.15-onnx-int8.zip
//
const sherpa_onnx = require('sherpa-onnx');

function createOnlineRecognizer() {
  const config = {
    modelConfig: {
      kaldi: {modelDir: './vosk-model-small-en-us-0.15-onnx-int8'},
      numThreads: 1,
    },
    enableEndpoint: 0,
  };
  return sherpa_onnx.createOnlineRecognizer(config);
}

const recognizer = createOnlineRecognizer();
const stream = recognizer.createStream();
const waveFilename = './vosk-model-small-en-us-0.15-onnx-int8/test_wavs/en.wav';
const wave = sherpa_onnx.readWave(waveFilename);

// Simulate streaming with 0.2-second chunks at the input sample rate.
const chunkSize = Math.max(1, Math.floor(wave.sampleRate * 0.2));
for (let offset = 0; offset < wave.samples.length; offset += chunkSize) {
  stream.acceptWaveform(
      wave.sampleRate, wave.samples.subarray(offset, offset + chunkSize));
  while (recognizer.isReady(stream)) {
    recognizer.decode(stream);
  }
  console.log(recognizer.getResult(stream).text);
}

// Flush the final chunk without artificial silence padding.
stream.inputFinished();
while (recognizer.isReady(stream)) {
  recognizer.decode(stream);
}
console.log(recognizer.getResult(stream).text);

stream.free();
recognizer.free();
