# Introduction

This folder contains `node-addon-api` wrapper for `sherpa-onnx`.

Caution: This folder is for developer only.

## Usage

```bash
git clone https://github.com/k2-fsa/sherpa-onnx
cd sherpa-onnx
mkdir build
cd build
cmake -DCMAKE_INSTALL_PREFIX=./install -DBUILD_SHARED_LIBS=ON ..
make -j install
export PKG_CONFIG_PATH=$PWD/install:$PKG_CONFIG_PATH
cd ../scripts/node-addon-api/
npm i
./node_modules/.bin/cmake-js compile --log-level verbose

# see test/test_asr_streaming_transducer.js
# for usages
```

Please see doc at <https://k2-fsa.github.io/sherpa/onnx/javascript-api/index.html>.

API doc can be found at <https://k2-fsa.github.io/sherpa/onnx/javascript-api/html/index.html>

## VAD stream processing

Use the same ordering as the C/C++/Python VAD examples: after each
`vad.process(stream)` call, inspect speech state and drain completed segments
inside that same readiness loop, before processing the next window.
`stream.acceptWaveform()` only queues audio; `process()` advances one model
window and updates speech state and the segment queue. Processing all ready
windows before inspecting the results can miss speech transitions and lets
segments accumulate in the finite VAD audio buffer.

```js
const stream = vad.createStream();
stream.acceptWaveform({samples, sampleRate});
while (vad.isReady(stream)) {
  vad.process(stream);
  const speechDetected = vad.isDetected(stream);
  // Use speechDetected here to observe transitions for this model window.
  while (!vad.isEmpty(stream)) {
    const segment = vad.front(stream);
    // Consume segment.samples at vad.sampleRate().
    vad.pop(stream);
  }
}

// At end of input, finalize and drain the last segment even if isReady() is false.
vad.flush(stream);
while (!vad.isEmpty(stream)) {
  const segment = vad.front(stream);
  // Consume the final segment.
  vad.pop(stream);
}
```

See the file and microphone examples in
[nodejs-addon-examples](../../nodejs-addon-examples/README.md).

`vad.front(stream, enableExternalBuffer)` and
`vad.currentSegment(stream, enableExternalBuffer)` use external buffers by
default (`true`), matching the legacy `vad.front()` behavior. Pass `false` to
copy segment samples into JavaScript-owned memory, which is needed by Electron
versions that reject external ArrayBuffers. The Node.js wrapper detects
Electron, warns once when `true` is requested, and selects the copy path.
Other runtimes that reject external buffers also fall back to a copy.

To disable external buffers for all supported APIs, call
`sherpaOnnx.setExternalBufferEnabled(false)` once after requiring the package.
This affects wave reading, VAD, speaker embeddings, speech denoisers, and
source separation. The default is `true`. Electron always uses copied buffers;
the wrapper warns once if an API requests an external buffer there.
