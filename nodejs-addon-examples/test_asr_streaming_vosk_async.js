// Copyright (c)  2026  TranHoaiPhu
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

  const waveFilename =
      './vosk-model-small-en-us-0.15-onnx-int8/test_wavs/en.wav';
  const recognizer = await sherpa_onnx.OnlineRecognizer.createAsync(config);
  console.log('Started');
  const start = Date.now();
  const stream = recognizer.createStream();
  const wave = sherpa_onnx.readWave(waveFilename);

  // Simulate incremental streaming using 0.2-second chunks at the input rate.
  const chunkSize = Math.max(1, Math.floor(wave.sampleRate * 0.2));
  let lastText = '';
  for (let offset = 0; offset < wave.samples.length; offset += chunkSize) {
    stream.acceptWaveform({
      sampleRate: wave.sampleRate,
      samples: wave.samples.subarray(offset, offset + chunkSize),
    });
    while (recognizer.isReady(stream)) {
      await recognizer.decodeAsync(stream);
    }
    const text = recognizer.getResult(stream).text;
    if (text && text !== lastText) {
      console.log('partial:', text);
      lastText = text;
    }
  }

  // Flush the final chunk without adding silence padding.
  stream.inputFinished();
  while (recognizer.isReady(stream)) {
    await recognizer.decodeAsync(stream);
  }
  const result = recognizer.getResult(stream);
  const stop = Date.now();
  console.log('Done');

  const elapsedSeconds = (stop - start) / 1000;
  const duration = wave.samples.length / wave.sampleRate;
  const rtf = elapsedSeconds / duration;
  console.log('Wave duration', duration.toFixed(3), 'seconds');
  console.log('Elapsed', elapsedSeconds.toFixed(3), 'seconds');
  console.log(
      `RTF = ${elapsedSeconds.toFixed(3)}/${duration.toFixed(3)} =`,
      rtf.toFixed(3));
  console.log(waveFilename);
  console.log('result\n', result);
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
