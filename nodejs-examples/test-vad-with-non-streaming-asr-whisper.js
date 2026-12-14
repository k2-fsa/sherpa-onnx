// Copyright (c)  2023-2024  Xiaomi Corporation (authors: Fangjun Kuang)

const sherpa_onnx = require('sherpa-onnx');
const {acceptWaveform, createVadConfig, flushVad} =
    require('./vad-example-utils');

function createRecognizer() {
  const config = {
    modelConfig: {
      whisper: {
        encoder: './sherpa-onnx-whisper-tiny.en/tiny.en-encoder.int8.onnx',
        decoder: './sherpa-onnx-whisper-tiny.en/tiny.en-decoder.int8.onnx',
        tailPaddings: 2000,
      },
      tokens: './sherpa-onnx-whisper-tiny.en/tiny.en-tokens.txt',
      debug: 0,
    }
  };

  return sherpa_onnx.createOfflineRecognizer(config);
}

function decodeSegment(recognizer, sampleRate, segment) {
  const stream = recognizer.createStream();
  try {
    stream.acceptWaveform(sampleRate, segment.samples);
    recognizer.decode(stream);
    return recognizer.getResult(stream).text.toLowerCase().trim();
  } finally {
    stream.free();
  }
}

const recognizer = createRecognizer();
const vad = sherpa_onnx.createVad(createVadConfig());
const vadStream = vad.createStream();
const wave = sherpa_onnx.readWave('./Obama.wav');
const vadSampleRate = vad.getSampleRate();
const chunkSize = Math.max(1, Math.floor(wave.sampleRate * 0.1));
const start = Date.now();

function printSegment(segment) {
  const text = decodeSegment(recognizer, vadSampleRate, segment);
  const begin = segment.start / vadSampleRate;
  const end = begin + segment.samples.length / vadSampleRate;
  if (text.length > 0) {
    console.log(`${begin.toFixed(2)} -- ${end.toFixed(2)}: ${text}`);
  }
}

try {
  for (let i = 0; i < wave.samples.length; i += chunkSize) {
    const chunk = wave.samples.subarray(i, i + chunkSize);
    for (const segment of acceptWaveform(
             vad, vadStream, wave.sampleRate, chunk)) {
      printSegment(segment);
    }
  }

  for (const segment of flushVad(vad, vadStream)) {
    printSegment(segment);
  }

  const elapsed = (Date.now() - start) / 1000;
  const duration = wave.samples.length / wave.sampleRate;
  console.log('Wave duration', duration.toFixed(3), 'seconds');
  console.log('Elapsed', elapsed.toFixed(3), 'seconds');
  console.log(
      `RTF = ${elapsed.toFixed(3)}/${duration.toFixed(3)} =`,
      (elapsed / duration).toFixed(3));
} finally {
  vadStream.free();
  vad.free();
  recognizer.free();
}
