// Copyright (c)  2026  Xiaomi Corporation
// This example decodes multiple files concurrently with Cohere Transcribe v2 Nano.
// Download and extract the model before running:
// curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2
// tar xvf sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2
// node test_asr_non_streaming_cohere_transcribe_async.js
// Model documentation:
// https://k2-fsa.github.io/sherpa/onnx/cohere_transcribe/index.html
//
// v2 supports explicit language codes or 'auto' for language detection, and
// transcript modes 'verbatim' (default) and 'clean'. v1 requires an explicit
// language code and does not support transcript modes. usePunct and useItn
// are supported only by v1; do not set them for v2.
const path = require('path');
const sherpa_onnx = require('sherpa-onnx-node');

/**
 * Create an OfflineRecognizer with Cohere Transcribe asynchronously.
 */
async function createRecognizerAsync(modelDir, numThreads = 2, debug = 0) {
  const config = {
    featConfig: {
      sampleRate: 16000,
      featureDim: 80,
    },
    modelConfig: {
      cohereTranscribe: {
        encoder: path.join(modelDir, 'cohere-encoder.int8.onnx'),
        decoder: path.join(modelDir, 'cohere-decoder.int8.onnx'),
      },
      tokens: path.join(modelDir, 'tokens.txt'),
      numThreads,
      provider: 'cpu',
      debug,
    },
  };

  return await sherpa_onnx.OfflineRecognizer.createAsync(config);
}

/**
 * Read a waveform and create a stream for decoding.
 * For v2, language may be an explicit code or 'auto'. v1 requires a code.
 */
function createStreamFromFile(recognizer, file, language) {
  const wave = sherpa_onnx.readWave(file);
  const stream = recognizer.createStream();
  stream.setOption('language', language);

  // For v2, uncomment this line to remove fillers and repetitions.
  // The default mode is 'verbatim', preserving fillers and repetitions.
  // stream.setOption('transcript_mode', 'clean');

  stream.acceptWaveform({sampleRate: wave.sampleRate, samples: wave.samples});
  return stream;
}

async function main() {
  const modelDir = './sherpa-onnx-cohere-transcribe-2.0-nano-int8';

  const recognizer = await createRecognizerAsync(modelDir);

  const testFiles = [
    {
      language: 'en',
      file: path.join(modelDir, 'test_wavs/en_us-1671__row_000110.wav'),
    },
    {
      language: 'fr',
      file: path.join(modelDir, 'test_wavs/fr_fr-1765__row_000184.wav'),
    },
    {
      // v2 can detect the language automatically; v1 requires 'zh' here.
      language: 'auto',
      file: path.join(modelDir, 'test_wavs/cmn_hans_cn-1972__row_000562.wav'),
    },
    {
      language: 'de',
      file: path.join(modelDir, 'test_wavs/de_de-1756__row_000453.wav'),
    },
    {
      language: 'es',
      file: path.join(modelDir, 'test_wavs/es_419-1664__row_000265.wav'),
    },
    {
      language: 'ja',
      file: path.join(modelDir, 'test_wavs/ja_jp-1744__row_000641.wav'),
    },
    {
      language: 'ko',
      file: path.join(modelDir, 'test_wavs/ko_kr-1679__row_000071.wav'),
    },
    {
      language: 'vi',
      file: path.join(modelDir, 'test_wavs/vi_vn-1675__row_000005.wav'),
    },
    {
      language: 'ar',
      file: path.join(modelDir, 'test_wavs/ar_eg-1672__row_000408.wav'),
    },
  ];

  const streams = testFiles.map(
      entry => createStreamFromFile(recognizer, entry.file, entry.language));

  const results =
      await Promise.all(streams.map(stream => recognizer.decodeAsync(stream)));

  console.log('Concurrent decode results:');
  testFiles.forEach((entry, i) => {
    console.log(`${entry.language} ${entry.file}: ${results[i].text}`);
  });
}

main().catch(console.error);
