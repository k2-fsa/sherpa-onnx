// Copyright (c)  2026  Xiaomi Corporation (authors: Fangjun Kuang)
//
// This example decodes an audio file with Cohere Transcribe v2 Nano.
// Download and extract the model before running:
// curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2
// tar xvf sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2
// node test-offline-cohere-transcribe.js
// Model documentation:
// https://k2-fsa.github.io/sherpa/onnx/cohere_transcribe/index.html
//
// v2 supports explicit language codes or 'auto' for language detection, and
// transcript modes 'verbatim' (default) and 'clean'. v1 requires an explicit
// language code and does not support transcript modes. usePunct and useItn
// are supported only by v1; do not set them for v2.
//
const sherpa_onnx = require('sherpa-onnx');

function createOfflineRecognizer() {
  const config = {
    modelConfig: {
      cohereTranscribe: {
        encoder:
            './sherpa-onnx-cohere-transcribe-2.0-nano-int8/cohere-encoder.int8.onnx',
        decoder:
            './sherpa-onnx-cohere-transcribe-2.0-nano-int8/cohere-decoder.int8.onnx',
      },
      tokens:
          './sherpa-onnx-cohere-transcribe-2.0-nano-int8/tokens.txt',
    }
  };

  return sherpa_onnx.createOfflineRecognizer(config);
}

const recognizer = createOfflineRecognizer();
const stream = recognizer.createStream();
stream.setOption('language', 'en');
// For v2, replace 'en' above with 'auto' to detect the spoken language:
// stream.setOption('language', 'auto');
// v1 requires an explicit language code such as 'en' or 'zh'.

// For v2, uncomment this line to remove fillers and repetitions.
// The default mode is 'verbatim', preserving fillers and repetitions.
// stream.setOption('transcript_mode', 'clean');

const waveFilename =
    './sherpa-onnx-cohere-transcribe-2.0-nano-int8/test_wavs/en_us-1671__row_000110.wav';
const wave = sherpa_onnx.readWave(waveFilename);
stream.acceptWaveform(wave.sampleRate, wave.samples);

recognizer.decode(stream);
const text = recognizer.getResult(stream).text;
console.log(text);

stream.free();
recognizer.free();
