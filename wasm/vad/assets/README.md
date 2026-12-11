# Introduction

## Download VAD models

Download one VAD model and put it into `wasm/vad/assets`:

- [Silero VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx)
- [TEN VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx)
- [FireRed VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx)

The browser example chooses the first model it finds in this order: Silero,
TEN, then FireRed. For example:

```bash
cd /path/to/sherpa-onnx/wasm/vad/assets
wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
```

The build and release workflow is
[wasm-simd-vad.yaml](https://github.com/k2-fsa/sherpa-onnx/blob/master/.github/workflows/wasm-simd-vad.yaml).
