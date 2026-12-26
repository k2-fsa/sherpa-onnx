const fs = require('fs');

function createVadConfig() {
  const model = fs.existsSync('./silero_vad.onnx') ? 'silero_vad.onnx' :
      fs.existsSync('./ten-vad.onnx')              ? 'ten-vad.onnx' :
      fs.existsSync('./fire_red_vad.onnx')         ? 'fire_red_vad.onnx' :
                                                     '';

  if (!model) {
    throw new Error(
        'Please provide silero_vad.onnx, ten-vad.onnx, or fire_red_vad.onnx');
  }

  const emptyModel = '';
  const config = {
    sileroVad: {
      model: model == 'silero_vad.onnx' ? `./${model}` : emptyModel,
      threshold: 0.25,
      minSpeechDuration: 0.5,
      minSilenceDuration: 0.5,
      maxSpeechDuration: 10,
      windowSize: 512,
    },
    tenVad: {
      model: model == 'ten-vad.onnx' ? `./${model}` : emptyModel,
      threshold: 0.25,
      minSpeechDuration: 0.5,
      minSilenceDuration: 0.5,
      maxSpeechDuration: 10,
      windowSize: 256,
    },
    fireRedVad: {
      model: model == 'fire_red_vad.onnx' ? `./${model}` : emptyModel,
      threshold: 0.5,
      minSpeechDuration: 0.25,
      minSilenceDuration: 0.25,
      maxSpeechDuration: 20,
    },
    numThreads: 1,
    provider: 'cpu',
    debug: false,
    bufferSizeInSeconds: 60,
  };

  console.log(`Using ${model}`);
  return config;
}

function* drainVad(vad, stream) {
  while (vad.isReady(stream) || !vad.isEmpty(stream)) {
    if (vad.isReady(stream)) {
      vad.process(stream);
    }
    while (!vad.isEmpty(stream)) {
      const segment = vad.front(stream);
      vad.pop(stream);
      yield segment;
    }
  }
}

function* acceptWaveform(vad, stream, sampleRate, samples) {
  stream.acceptWaveform(sampleRate, samples);
  yield* drainVad(vad, stream);
}

function* flushVad(vad, stream) {
  vad.flush(stream);
  yield* drainVad(vad, stream);
}

module.exports = {
  acceptWaveform,
  createVadConfig,
  flushVad,
};
