// This file copies and modifies code
// from https://mdn.github.io/web-dictaphone/scripts/app.js
// and https://gist.github.com/meziantou/edb7217fddfbb70e899e

const startBtn = document.getElementById('startBtn');
const stopBtn = document.getElementById('stopBtn');
const clearBtn = document.getElementById('clearBtn');
const soundClips = document.getElementById('sound-clips');
const speechIndicator = document.getElementById('speech-indicator');

let textArea = document.getElementById('results');

let lastResult = '';
let resultList = [];

clearBtn.onclick = function() {
  resultList = [];
  textArea.value = getDisplayResult();
  textArea.scrollTop = textArea.scrollHeight;  // auto scroll
};

function getDisplayResult() {
  const results = resultList.filter((result) => result !== '');
  if (lastResult !== '') {
    results.push(lastResult);
  }

  return results.map((result, index) => `${index}: ${result}`).join('\n');
}

function updateSpeechIndicator(detected) {
  speechIndicator.classList.toggle('speech-detected', detected);
  speechIndicator.setAttribute(
      'aria-label', detected ? 'Speech detected' : 'No speech detected');
}

Module = {};

let audioCtx;
let mediaStream;

let recordSampleRate;  // sample rate of the audio context
let vadSampleRate;
let recorder = null;   // the microphone
let vad = null;
let vadStream = null;
let recognizer = null;
let printed = false;
let microphoneStatsWindow;
let microphoneStatsWindowIndex = 0;
let microphoneStatsWindowSamples = 0;
let microphoneStatsSumSquares = 0;
let microphoneStatsLogged = false;

function resetMicrophoneStats() {
  microphoneStatsWindow.fill(0);
  microphoneStatsWindowIndex = 0;
  microphoneStatsWindowSamples = 0;
  microphoneStatsSumSquares = 0;
}

function updateMicrophoneStats(samples) {
  if (microphoneStatsLogged) {
    return;
  }

  for (const sample of samples) {
    const oldSample = microphoneStatsWindow[microphoneStatsWindowIndex];
    microphoneStatsSumSquares -= oldSample * oldSample;
    microphoneStatsWindow[microphoneStatsWindowIndex] = sample;
    microphoneStatsSumSquares += sample * sample;
    microphoneStatsWindowIndex =
        (microphoneStatsWindowIndex + 1) % microphoneStatsWindow.length;
    microphoneStatsWindowSamples =
        Math.min(microphoneStatsWindowSamples + 1,
                 microphoneStatsWindow.length);
  }
}

function logMicrophoneStats() {
  if (microphoneStatsLogged || microphoneStatsWindowSamples === 0) {
    return;
  }

  let min = Infinity;
  let max = -Infinity;
  for (const sample of microphoneStatsWindow) {
    min = Math.min(min, sample);
    max = Math.max(max, sample);
  }
  const rms = Math.sqrt(
      microphoneStatsSumSquares / microphoneStatsWindowSamples);
  console.log(
      `Microphone audio before the first VAD segment ends ` +
      `(last 3 seconds): RMS=${rms.toFixed(6)}, min=${min.toFixed(6)}, ` +
      `max=${max.toFixed(6)}`);
  microphoneStatsLogged = true;
}

function fileExists(filename) {
  const filenameLen = Module.lengthBytesUTF8(filename) + 1;
  const buffer = Module._malloc(filenameLen);
  Module.stringToUTF8(filename, buffer, filenameLen);

  let exists = Module._SherpaOnnxFileExists(buffer);

  Module._free(buffer);

  return exists;
}

function initOfflineRecognizer() {
  let config = {
    modelConfig: {
      debug: 1,
      tokens: './tokens.txt',
    },
  };
  if (fileExists('sense-voice.onnx') == 1) {
    config.modelConfig.senseVoice = {
      model: './sense-voice.onnx',
      useInverseTextNormalization: 1,
    };
  } else if (fileExists('whisper-encoder.onnx')) {
    config.modelConfig.whisper = {
      encoder: './whisper-encoder.onnx',
      decoder: './whisper-decoder.onnx',
    };
  } else if (fileExists('transducer-encoder.onnx')) {
    config.modelConfig.transducer = {
      encoder: './transducer-encoder.onnx',
      decoder: './transducer-decoder.onnx',
      joiner: './transducer-joiner.onnx',
    };
    config.modelConfig.modelType = 'transducer';
  } else if (fileExists('nemo-transducer-encoder.onnx')) {
    config.modelConfig.transducer = {
      encoder: './nemo-transducer-encoder.onnx',
      decoder: './nemo-transducer-decoder.onnx',
      joiner: './nemo-transducer-joiner.onnx',
    };
    config.modelConfig.modelType = 'nemo_transducer';
  } else if (fileExists('paraformer.onnx')) {
    config.modelConfig.paraformer = {
      model: './paraformer.onnx',
    };
  } else if (fileExists('telespeech.onnx')) {
    config.modelConfig.telespeechCtc = './telespeech.onnx';
  } else if (fileExists('moonshine-preprocessor.onnx')) {
    config.modelConfig.moonshine = {
      preprocessor: './moonshine-preprocessor.onnx',
      encoder: './moonshine-encoder.onnx',
      uncachedDecoder: './moonshine-uncached-decoder.onnx',
      cachedDecoder: './moonshine-cached-decoder.onnx'
    };
  } else if (fileExists('moonshine-merged-decoder.ort')) {
    config.modelConfig.moonshine = {
      encoder: './moonshine-encoder.ort',
      mergedDecoder: './moonshine-merged-decoder.ort'
    };
  } else if (fileExists('dolphin.onnx')) {
    config.modelConfig.dolphin = {model: './dolphin.onnx'};
  } else if (fileExists('zipformer-ctc.onnx')) {
    config.modelConfig.zipformerCtc = {
      model: './zipformer-ctc.onnx',
    };
  } else {
    console.log('Please specify a model.');
    alert('Please specify a model.');
  }

  recognizer = new globalThis[Symbol.for('sherpaOnnx.OfflineRecognizer')](
      config, Module);
}

// https://emscripten.org/docs/api_reference/module.html#Module.locateFile
Module.locateFile = function(path, scriptDirectory = '') {
  console.log(`path: ${path}, scriptDirectory: ${scriptDirectory}`);
  return scriptDirectory + path;
};

// https://emscripten.org/docs/api_reference/module.html#Module.locateFile
Module.setStatus = function(status) {
  console.log(`status ${status}`);
  const statusElement = document.getElementById('status');
  if (status == 'Running...') {
    status = 'Model downloaded. Initializing recognizer...'
  }

  const downloadMatch = status.match(/Downloading data... \((\d+)\/(\d+)\)/);
  if (downloadMatch) {
    const downloaded = BigInt(downloadMatch[1]);
    const total = BigInt(downloadMatch[2]);
    const percent =
        total === 0 ? 0.00 : Number((downloaded * 10000n) / total) / 100;
    const downloadedMB = Number(downloaded) / (1024 * 1024);
    const totalMB = Number(total) / (1024 * 1024);
    status = `Downloading data... ${percent.toFixed(2)}% (${downloadedMB.toFixed(2)} MB/${
        totalMB.toFixed(2)} MB)`;
    console.log(`here ${status}`)
  }

  statusElement.textContent = status;
  if (status === '') {
    statusElement.style.display = 'none';
    // statusElement.parentNode.removeChild(statusElement);

    document.querySelectorAll('.tab-content').forEach((tabContentElement) => {
      tabContentElement.classList.remove('loading');
    });
  } else {
    statusElement.style.display = 'block';
    document.querySelectorAll('.tab-content').forEach((tabContentElement) => {
      tabContentElement.classList.add('loading');
    });
  }
};

Module.onRuntimeInitialized = function() {
  console.log('inited!');

  startBtn.disabled = false;

  const config = {
    sileroVad: {model: '', minSilenceDuration: 0.25},
    tenVad: {model: '', minSilenceDuration: 0.25},
    fireRedVad: {model: '', minSilenceDuration: 0.25},
    numThreads: 1,
    provider: 'cpu',
    bufferSizeInSeconds: 30,
  };
  if (fileExists('silero_vad.onnx') == 1) {
    config.sileroVad.model = 'silero_vad.onnx';
  } else if (fileExists('ten-vad.onnx') == 1) {
    config.tenVad.model = 'ten-vad.onnx';
  } else if (fileExists('fire_red_vad.onnx') == 1) {
    config.fireRedVad.model = 'fire_red_vad.onnx';
  }
  vad = globalThis[Symbol.for('sherpaOnnx.createVad')](Module, config);
  vadStream = vad.createStream();
  vadSampleRate = vad.getSampleRate();
  updateSpeechIndicator(false);
  console.log('vad is created!', vad);

  initOfflineRecognizer();
};

function processAudio(e) {
  if (!vad || !vadStream || !recognizer) {
    return;
  }
  const samples = new Float32Array(e.inputBuffer.getChannelData(0));
  updateMicrophoneStats(samples);
  vadStream.acceptWaveform(recordSampleRate, samples);
  processVadStream();
  renderResults();
}

function processVadStream() {
  while (vad.isReady(vadStream)) {
    vad.process(vadStream);
    const detected = vad.isDetected(vadStream);
    updateSpeechIndicator(detected);

    if (detected && !printed) {
      printed = true;
      lastResult = 'Speech detected';
    } else if (!detected) {
      printed = false;
      lastResult = '';
    }

    processVadSegments();
  }

  processVadSegments();
}

function processVadSegments() {
  while (!vad.isEmpty(vadStream)) {
    logMicrophoneStats();
    const segment = vad.front(vadStream);
    vad.pop(vadStream);
    processVadSegment(segment);
  }
}

function processVadSegment(segment) {
  const duration = segment.samples.length / vadSampleRate;
  let result = `Duration: ${duration.toFixed(3)} seconds`;

  const stream = recognizer.createStream();
  stream.acceptWaveform(vadSampleRate, segment.samples);
  recognizer.decode(stream);
  const recognitionResult = recognizer.getResult(stream);
  stream.free();

  if (recognitionResult.text !== '') {
    result += `. Result: ${recognitionResult.text}`;
  }

  resultList.push(result);
  appendAudioClip(segment.samples, result);
}

function appendAudioClip(samples, label) {
  const pcmSamples = new Int16Array(samples.length);
  for (let i = 0; i < samples.length; ++i) {
    const sample = Math.max(-1, Math.min(1, samples[i]));
    pcmSamples[i] = sample * 32767;
  }

  const clipContainer = document.createElement('article');
  const clipLabel = document.createElement('p');
  const audio = document.createElement('audio');
  const deleteButton = document.createElement('button');
  const clipName = `${new Date().toISOString()}--${label}`;

  clipContainer.classList.add('clip');
  audio.controls = true;
  deleteButton.textContent = 'Delete';
  deleteButton.className = 'delete';
  clipLabel.textContent = clipName;
  clipContainer.appendChild(audio);
  clipContainer.appendChild(clipLabel);
  clipContainer.appendChild(deleteButton);
  soundClips.appendChild(clipContainer);

  audio.src = window.URL.createObjectURL(toWav(pcmSamples));
  deleteButton.onclick = function(e) {
    e.target.parentNode.remove();
  };
  clipLabel.onclick = function() {
    const existingName = clipLabel.textContent;
    const newClipName = prompt('Enter a new name for your sound clip?');
    clipLabel.textContent = newClipName === null ? existingName : newClipName;
  };
}

function renderResults() {
  textArea.value = getDisplayResult();
  textArea.scrollTop = textArea.scrollHeight;
}

function startRecording() {
  audioCtx.resume().then(() => {
    if (audioCtx.state != 'running') {
      console.error(`AudioContext is not running: ${audioCtx.state}`);
      return;
    }

    mediaStream.connect(recorder);
    recorder.connect(audioCtx.destination);
    if (!microphoneStatsLogged) {
      resetMicrophoneStats();
    }

    console.log('recorder started');
    stopBtn.disabled = false;
    startBtn.disabled = true;
  }).catch((error) => {
    console.error('Failed to start microphone audio:', error);
  });
}

function stopRecording() {
  if (!vad || !vadStream) {
    return;
  }
  vad.flush(vadStream);
  processVadStream();
  vad.reset(vadStream);
  printed = false;
  lastResult = '';
  updateSpeechIndicator(false);
  textArea.value = getDisplayResult();
  console.log('recorder stopped');

  // stopBtn recording
  recorder.disconnect(audioCtx.destination);
  mediaStream.disconnect(recorder);

  startBtn.style.background = '';
  startBtn.style.color = '';
  // mediaRecorder.requestData();

  stopBtn.disabled = true;
  startBtn.disabled = false;
}

function setupAudioRecorder(stream) {
  if (!audioCtx) {
    audioCtx = new AudioContext();
  }
  console.log(audioCtx);
  recordSampleRate = audioCtx.sampleRate;
  microphoneStatsWindow = new Float32Array(recordSampleRate * 3);

  mediaStream = audioCtx.createMediaStreamSource(stream);
  console.log('media stream', mediaStream);

  const bufferSize = 4096;
  const numberOfInputChannels = 1;
  const numberOfOutputChannels = 2;
  recorder = audioCtx.createScriptProcessor ?
      audioCtx.createScriptProcessor(
          bufferSize, numberOfInputChannels, numberOfOutputChannels) :
      audioCtx.createJavaScriptNode(
          bufferSize, numberOfInputChannels, numberOfOutputChannels);

  console.log('recorder', recorder);
  recorder.onaudioprocess = processAudio;
  startBtn.onclick = startRecording;
  stopBtn.onclick = stopRecording;
}

function handleAudioInputError(error) {
  console.log('The following error occurred: ' + error);
}

function initializeAudioInput() {
  if (!navigator.mediaDevices.getUserMedia) {
    console.log('getUserMedia not supported on your browser!');
    alert('getUserMedia not supported on your browser!');
    return;
  }

  console.log('getUserMedia supported.');
  navigator.mediaDevices.getUserMedia({audio: true}).then(
      setupAudioRecorder, handleAudioInputError);
}

initializeAudioInput();

// this function is copied/modified from
// https://gist.github.com/meziantou/edb7217fddfbb70e899e
function toWav(samples) {
  let buf = new ArrayBuffer(44 + samples.length * 2);
  var view = new DataView(buf);

  // http://soundfile.sapp.org/doc/WaveFormat/
  //                   F F I R
  view.setUint32(0, 0x46464952, true);               // chunkID
  view.setUint32(4, 36 + samples.length * 2, true);  // chunkSize
  //                   E V A W
  view.setUint32(8, 0x45564157, true);  // format
                                        //
  //                      t m f
  view.setUint32(12, 0x20746d66, true);          // subchunk1ID
  view.setUint32(16, 16, true);                  // subchunk1Size, 16 for PCM
  view.setUint32(20, 1, true);                   // audioFormat, 1 for PCM
  view.setUint16(22, 1, true);                   // numChannels: 1 channel
  view.setUint32(24, vadSampleRate, true);  // sampleRate
  view.setUint32(28, vadSampleRate * 2, true);  // byteRate
  view.setUint16(32, 2, true);                       // blockAlign
  view.setUint16(34, 16, true);                      // bitsPerSample
  view.setUint32(36, 0x61746164, true);              // Subchunk2ID
  view.setUint32(40, samples.length * 2, true);      // subchunk2Size

  let offset = 44;
  for (let i = 0; i < samples.length; ++i) {
    view.setInt16(offset, samples[i], true);
    offset += 2;
  }

  return new Blob([view], {type: 'audio/wav'});
}
