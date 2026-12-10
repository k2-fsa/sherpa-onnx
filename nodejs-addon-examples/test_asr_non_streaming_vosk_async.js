// Copyright (c)  2026  Xiaomi Corporation
const sherpa_onnx = require('sherpa-onnx-node');

// Download and extract the exported Vosk ONNX model before running:
// wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/vosk-model-small-en-us-0.15-onnx-int8.zip
// unzip vosk-model-small-en-us-0.15-onnx-int8.zip

async function main() {
  const config = {
    modelConfig: {
      kaldi: {modelDir: './vosk-model-small-en-us-0.15-onnx-int8'},
      numThreads: 2,
      provider: 'cpu',
      debug: 1,
    },
  };

  const waveFilename = './vosk-model-small-en-us-0.15-onnx-int8/test_wavs/en.wav';
  const recognizer = await sherpa_onnx.OfflineRecognizer.createAsync(config);
  console.log('Started');
  let start = Date.now();
  const stream = recognizer.createStream();
  const wave = sherpa_onnx.readWave(waveFilename);
  stream.acceptWaveform({sampleRate: wave.sampleRate, samples: wave.samples});

  const result = await recognizer.decodeAsync(stream);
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
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
