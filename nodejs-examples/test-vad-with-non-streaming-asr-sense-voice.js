// Copyright (c)  2026  Xiaomi Corporation

const sherpa_onnx = require('sherpa-onnx');
const {acceptWaveform, createVadConfig, flushVad} =
    require('./vad-example-utils');

function createRecognizer() {
  const dir = './sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17';
  return sherpa_onnx.createOfflineRecognizer({
    modelConfig: {
      senseVoice: {
        model: `${dir}/model.int8.onnx`,
        language: 'auto',
        useInverseTextNormalization: 1,
      },
      tokens: `${dir}/tokens.txt`,
      numThreads: 1,
      debug: 0,
    },
  });
}

function decodeSegment(recognizer, sampleRate, segment) {
  const stream = recognizer.createStream();
  try {
    stream.acceptWaveform(sampleRate, segment.samples);
    recognizer.decode(stream);
    return recognizer.getResult(stream).text.trim();
  } finally {
    stream.free();
  }
}

const recognizer = createRecognizer();
const vad = sherpa_onnx.createVad(createVadConfig());
const vadStream = vad.createStream();
const wave = sherpa_onnx.readWave('./lei-jun-test.wav');
const vadSampleRate = vad.getSampleRate();
const chunkSize = Math.max(1, Math.floor(wave.sampleRate * 0.1));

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
} finally {
  vadStream.free();
  vad.free();
  recognizer.free();
}
