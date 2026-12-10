// Copyright (c)  2026  Xiaomi Corporation
//
// Download and extract the exported Vosk ONNX model before running:
// wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/vosk-model-small-en-us-0.15-onnx-int8.zip
// unzip vosk-model-small-en-us-0.15-onnx-int8.zip
//
const sherpa_onnx = require('sherpa-onnx');

function createOfflineRecognizer() {
  const config = {
    modelConfig: {
      kaldi: {modelDir: './vosk-model-small-en-us-0.15-onnx-int8'},
      numThreads: 1,
    },
  };
  return sherpa_onnx.createOfflineRecognizer(config);
}

const recognizer = createOfflineRecognizer();
const stream = recognizer.createStream();
const waveFilename = './vosk-model-small-en-us-0.15-onnx-int8/test_wavs/en.wav';
const wave = sherpa_onnx.readWave(waveFilename);

stream.acceptWaveform(wave.sampleRate, wave.samples);
recognizer.decode(stream);
console.log(recognizer.getResult(stream).text);

stream.free();
recognizer.free();
