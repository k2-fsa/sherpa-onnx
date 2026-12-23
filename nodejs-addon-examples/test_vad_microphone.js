// Copyright (c)  2023-2024  Xiaomi Corporation (authors: Fangjun Kuang)
//
// Detect speech in microphone audio using the VAD stream API.
//
// Run from nodejs-addon-examples with a working default input microphone:
//   npm install
//   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
//   node ./test_vad_microphone.js
//
// Speak into the microphone; press Ctrl+C to stop.

const cpal = require('node-cpal');

const sherpa_onnx = require('sherpa-onnx-node');

function createVad() {
  // please download silero_vad.onnx from
  // https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
  //
  // OR
  //
  // please download ten-vad.onnx from
  // https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx
  const config = {
    sileroVad: {
      // model: '',
      model: './silero_vad.onnx',
      threshold: 0.5,
      minSpeechDuration: 0.25,
      minSilenceDuration: 0.5,
    },
    tenVad: {
      model: '',
      // model: './ten-vad.onnx',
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

const vad = createVad();
const vadStream = vad.createStream();

const inputDevice = cpal.getDefaultInputDevice();
const deviceConfig = cpal.getDefaultInputConfig(inputDevice.deviceId);
const nativeSampleRate = deviceConfig.sampleRate;

console.log(
    `Device: ${inputDevice.name}, native sample rate: ${nativeSampleRate} Hz`);

let printed = false;
let index = 0;

const inputStream = cpal.createStream(
    inputDevice.deviceId,
    true,  // true = input/recording stream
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
          const filename = `${index}-${
                               new Date()
                                   .toLocaleTimeString('en-US', {hour12: false})
                                   .split(' ')[0]}.wav`
                               .replace(/:/g, '-');
          sherpa_onnx.writeWave(
              filename,
              {samples: segment.samples, sampleRate: vad.sampleRate()});
          const duration = segment.samples.length / vad.sampleRate();
          console.log(`${index} End of speech. Duration: ${duration} seconds`);
          console.log(`Saved to ${filename}`);
          index += 1;
        }
      }
    });

console.log('Started! Please speak');

process.on('SIGINT', () => {
  cpal.closeStream(inputStream);
  console.log('Free resources');
  process.exit(0);
});
