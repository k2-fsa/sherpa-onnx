// Copyright (c)  2023-2024  Xiaomi Corporation (authors: Fangjun Kuang)

const sherpa_onnx = require('sherpa-onnx');
const {acceptWaveform, createVadConfig, flushVad} =
    require('./vad-example-utils');

function createRecognizer() {
  const dir = './sherpa-onnx-moonshine-tiny-en-int8';
  const config = {
    modelConfig: {
      moonshine: {
        preprocessor: `${dir}/preprocess.onnx`,
        encoder: `${dir}/encode.int8.onnx`,
        uncachedDecoder: `${dir}/uncached_decode.int8.onnx`,
        cachedDecoder: `${dir}/cached_decode.int8.onnx`,
      },
      tokens: `${dir}/tokens.txt`,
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
