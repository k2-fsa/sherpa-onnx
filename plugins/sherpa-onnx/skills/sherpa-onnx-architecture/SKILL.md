---
name: sherpa-onnx-architecture
description: Explains sherpa-onnx's C++ core layout and model-dispatch pattern (OnlineRecognizer, OfflineRecognizer, OfflineTts, VAD, and related *Impl::Create factories). Use when adding or changing a model family, reading how configs register CLI flags, or locating where a speech feature is implemented.
---

# sherpa-onnx architecture

## What this repo is

Offline/streaming ASR, TTS, VAD, speaker diarization/ID, keyword spotting,
punctuation, speech enhancement, source separation, forced alignment, and
related tasks on ONNX Runtime (plus RKNN/QNN/Axera/Ascend/etc.). Core is C++;
every other language binding wraps it.

Docs hub: https://k2-fsa.github.io/sherpa/onnx/index.html  
Support: https://github.com/k2-fsa/sherpa-onnx/issues  
Community: https://discord.gg/fJdxzg2VbG

## Layout

- `sherpa-onnx/csrc/` — C++ core (~600 files) and CLI executables.
- `sherpa-onnx/c-api/` — C API + `cxx-api`.
- `sherpa-onnx/python/csrc` + `sherpa-onnx/python/sherpa_onnx` — pybind11 + Python package.
- `sherpa-onnx/jni`, `java-api`, `kotlin-api` — JVM / Android.
- `sherpa-onnx/rust`, `pascal-api`, plus example trees: `swift-api-examples`,
  `dotnet-examples`, `go-api-examples`, `nodejs-addon-examples`, `flutter`,
  `dart-api-examples`, `harmony-os`, `wasm`, …
- `cmake/` — dependency fetch scripts (downloaded at configure time).
- `scripts/` — model export/conversion helpers (not part of the default build).
- `.github/workflows/` — platform and language CI matrix.

## Model-dispatch pattern

Public facades (`OnlineRecognizer`, `OfflineRecognizer`, `OfflineTts`, …) hold
a `*Impl` created by `*Impl::Create(config)` in the matching `*-impl.cc`.
`Create` inspects the config / model metadata and picks a concrete
implementation, for example:

- Offline: `offline-recognizer-<model>-impl.h`
- Online: `online-recognizer-{transducer,ctc,paraformer}-impl.h` (and Nemo /
  RKNN / QNN variants under `sherpa-onnx/csrc/rknn/` and `.../qnn/`)

Each model family typically has:

- `*-model.{h,cc}`
- `*-model-config.{h,cc}`
- `*-model-meta-data.h` (when needed)

**Adding a model** means: new model + config + impl, register it in the
dispatcher `Create`, add sources to `sherpa-onnx/csrc/CMakeLists.txt`, then
plumb the same `Config` fields through every language binding that exposes
that facade (see the bindings skill).

## Configs

Config structs expose:

- `Register(ParseOptions*)` — CLI flags
- `Validate()`
- `ToString()`

Bindings should expose the same fields the C++ config registers.

## VAD

`VadModel` implementations (`silero-vad-model`, `ten-vad-model`) sit behind
`VoiceActivityDetector`, which segments speech using a `CircularBuffer`.

## Guidance while editing

1. Find the facade the user cares about, then open its `*-impl.cc` `Create`
   to see which concrete impls already exist.
2. Mirror naming and file layout of the closest existing model family.
3. Keep metadata-driven dispatch; do not hard-code paths only in one binding.
4. After C++ changes that affect public config or behavior, update bindings
   and the relevant `*-examples` tree that CI builds.
