// Copyright (c)  2023-2024  Xiaomi Corporation (authors: Fangjun Kuang)
//
// Transcribe microphone speech with Silero VAD and NeMo CTC offline ASR.
//
// Run from nodejs-addon-examples with a working default input microphone:
//   npm install
//   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-fast-conformer-ctc-be-de-en-es-fr-hr-it-pl-ru-uk-20k.tar.bz2
//   tar xvf sherpa-onnx-nemo-fast-conformer-ctc-be-de-en-es-fr-hr-it-pl-ru-uk-20k.tar.bz2
//   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
//   node ./test_vad_asr_non_streaming_nemo_ctc_microphone.js
//
// Speak into the microphone; press Ctrl+C to stop.

const cpal = require('node-cpal');


const sherpa_onnx = require('sherpa-onnx-node');

function createRecognizer() {
  // Please download test files from
  // https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models
  const config = {
    'featConfig': {
      'sampleRate': 16000,
      'featureDim': 80,
    },
    'modelConfig': {
      'nemoCtc': {
        'model':
            './sherpa-onnx-nemo-fast-conformer-ctc-be-de-en-es-fr-hr-it-pl-ru-uk-20k/model.onnx',
      },
      'tokens':
          './sherpa-onnx-nemo-fast-conformer-ctc-be-de-en-es-fr-hr-it-pl-ru-uk-20k/tokens.txt',
      'numThreads': 2,
      'provider': 'cpu',
      'debug': 1,
    }
  };

  return new sherpa_onnx.OfflineRecognizer(config);
}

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

const recognizer = createRecognizer();
const vad = createVad();
const vadStream = vad.createStream();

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

        while (!vad.isEmpty(vadStream)) {
          const segment = vad.front(vadStream);
          vad.pop(vadStream);
          const stream = recognizer.createStream();
          stream.acceptWaveform({
            samples: segment.samples,
            sampleRate: vad.sampleRate()
          });
          recognizer.decode(stream);
          const r = recognizer.getResult(stream);
          if (r.text.length > 0) {
            const text = r.text.toLowerCase().trim();
            console.log(`${index}: ${text}`);

            const filename = `${index}-${text}-${
                                 new Date()
                                     .toLocaleTimeString('en-US', {hour12: false})
                                     .split(' ')[0]}.wav`
                                 .replace(/:/g, '-');

            sherpa_onnx.writeWave(
                filename,
                {samples: segment.samples, sampleRate: vad.sampleRate()});

            index += 1;
          }
        }
      }
    });

console.log('Started! Please speak');
