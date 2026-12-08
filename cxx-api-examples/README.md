# C++ API examples

These examples use the C++ wrapper in `sherpa-onnx/c-api/cxx-api.h`.
Model download instructions are included at the top of each example.

## Vosk ONNX speech recognition

- [vosk-cxx-api.cc](./vosk-cxx-api.cc): non-streaming recognition.
- [streaming-vosk-cxx-api.cc](./streaming-vosk-cxx-api.cc): streaming recognition
  with partial results and endpoint detection.

Both examples use the exported `vosk-model-small-en-us-0.15-onnx-int8`
model and its bundled `test_wavs/en.wav`; no command-line arguments are needed.
Configure `model_config.kaldi.model_dir` with the exported model directory.
Feature settings, decoder options, and vocabulary are loaded from that directory.

With C API examples enabled in the CMake build, build these targets with:

```bash
cmake --build build --target vosk-cxx-api streaming-vosk-cxx-api
```

Run the binaries from the directory containing the downloaded model:

```bash
./build/bin/vosk-cxx-api
./build/bin/streaming-vosk-cxx-api
```
