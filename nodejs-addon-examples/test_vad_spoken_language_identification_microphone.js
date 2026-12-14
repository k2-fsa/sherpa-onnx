// Copyright (c)  2023-2024  Xiaomi Corporation (authors: Fangjun Kuang)
//
// Detect microphone speech with Silero VAD and identify its language with Whisper.
//
// Run from nodejs-addon-examples with a working default input microphone:
//   npm install
//   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-tiny.tar.bz2
//   tar xvf sherpa-onnx-whisper-tiny.tar.bz2
//   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
//   node ./test_vad_spoken_language_identification_microphone.js
//
// Speak into the microphone; press Ctrl+C to stop.

const cpal = require('node-cpal');


const sherpa_onnx = require('sherpa-onnx-node');

function createVad() {
  // please download silero_vad.onnx from
  // https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
  const config = {
    sileroVad: {
      model: './silero_vad.onnx',
      threshold: 0.5,
      minSpeechDuration: 0.25,
      minSilenceDuration: 0.5,
    },
    debug: true,
    numThreads: 1,
  };

  const bufferSizeInSeconds = 60;

  return new sherpa_onnx.Vad(config, bufferSizeInSeconds);
}

// Please download test files from
// https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models
function createSpokenLanguageID() {
  const config = {
    whisper: {
      encoder: './sherpa-onnx-whisper-tiny/tiny-encoder.int8.onnx',
      decoder: './sherpa-onnx-whisper-tiny/tiny-decoder.int8.onnx',
    },
    debug: true,
    numThreads: 1,
    provider: 'cpu',
  };
  return new sherpa_onnx.SpokenLanguageIdentification(config);
}

const slid = createSpokenLanguageID();
const vad = createVad();
const vadStream = vad.createStream();

const display = new Intl.DisplayNames(['en'], {type: 'language'});

const inputDevice = cpal.getDefaultInputDevice();
const deviceConfig = cpal.getDefaultInputConfig(inputDevice.deviceId);
const nativeSampleRate = deviceConfig.sampleRate;

let printed = false;
let index = 0;

const inputStream = cpal.createStream(
    inputDevice.deviceId,
    true,
    {
      sampleRate: nativeSampleRate,
      channels: 1,
      format: 'f32',
    },
    (data) => {
      vadStream.acceptWaveform({samples: data, sampleRate: nativeSampleRate});
      while (vad.isReady(vadStream)) {
        vad.process(vadStream);

        if (vad.isDetected(vadStream) && !printed) {
          console.log(`${index}: Detected speech`);
          printed = true;
        }

        if (!vad.isDetected(vadStream)) {
          printed = false;
        }

        while (!vad.isEmpty(vadStream)) {
          const segment = vad.front(vadStream);
          vad.pop(vadStream);

          const stream = slid.createStream();
          stream.acceptWaveform(
              {samples: segment.samples, sampleRate: vad.sampleRate()});
          const lang = slid.compute(stream);
          const fullLang = display.of(lang);

          const filename = `${index}-${fullLang}-${
                               new Date()
                                   .toLocaleTimeString('en-US', {hour12: false})
                                   .split(' ')[0]}.wav`
                               .replace(/:/g, '-');

          sherpa_onnx.writeWave(
              filename,
              {samples: segment.samples, sampleRate: vad.sampleRate()});
          const duration = segment.samples.length / vad.sampleRate();
          console.log(`${index} End of speech. Duration: ${
              duration} seconds.\n Detected language: ${fullLang}`);
          console.log(`Saved to ${filename}`);
          index += 1;
        }
      }
    });

process.on('SIGINT', () => {
  cpal.closeStream(inputStream);
  console.log('Free resources');
  process.exit(0);
});

console.log('Started! Please speak');
