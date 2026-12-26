// Check that Silero VAD, TEN VAD, and FireRed VAD can each create an input
// stream with a valid sample rate and an empty speech segment queue.
//
// Run from nodejs-addon-examples:
//   npm install
//   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
//   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx
//   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx
//   node ./test_vad_models.js
//
// Exits successfully without output when all checks pass.

const sherpa_onnx = require('sherpa-onnx-node');

for (const model of [
  {sileroVad: {model: './silero_vad.onnx'}},
  {tenVad: {model: './ten-vad.onnx'}},
  {fireRedVad: {model: './fire_red_vad.onnx'}},
]) {
  const vad = new sherpa_onnx.Vad({...model, numThreads: 1, provider: 'cpu'}, 30);
  const stream = vad.createStream();
  if (vad.sampleRate() <= 0 || vad.isEmpty(stream) === false) {
    throw new Error('Invalid VAD stream initialization');
  }
}
