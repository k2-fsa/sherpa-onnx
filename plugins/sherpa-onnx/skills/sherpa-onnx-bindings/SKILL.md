---
name: sherpa-onnx-bindings
description: Checklist for mirroring sherpa-onnx C++ API and config changes across language bindings (C/cxx-api, Python, JNI/Java/Kotlin, Rust, Pascal, Swift/dotnet/Go/Node/Flutter/Dart/HarmonyOS/WASM examples). Use when adding a config field, new public class, or feature that must stay consistent across bindings—especially Kotlin Android AAR symlinks.
---

# Language bindings checklist

Language bindings are thin layers over `sherpa-onnx/csrc/`. A new config field
or public type usually has to be mirrored in each binding that exposes that
surface, plus the matching `*-examples` directory that CI exercises.

## Binding map

| Surface | Location |
|---------|----------|
| C API + cxx-api | `sherpa-onnx/c-api/` |
| Python (pybind11 + package) | `sherpa-onnx/python/csrc`, `sherpa-onnx/python/sherpa_onnx` |
| JNI / Java / Kotlin | `sherpa-onnx/jni`, `sherpa-onnx/java-api`, `sherpa-onnx/kotlin-api` |
| Rust | `sherpa-onnx/rust` |
| Pascal | `sherpa-onnx/pascal-api` |
| Swift / .NET / Go / Node / Flutter / Dart / HarmonyOS / WASM | corresponding `*-examples`, `flutter`, `dart-api-examples`, `harmony-os`, `wasm` trees |

Start from the C++ config's `Register` / public header, then walk each binding
that already exposes the same facade (for example `OfflineRecognizer` or
`OfflineTts`) and add the field the same way neighboring fields are wired.

## Kotlin → Android AAR symlinks

When a new class is added under `sherpa-onnx/kotlin-api/` (for example a forced
aligner), also add a **relative symlink** in:

`android/SherpaOnnxAar/sherpa_onnx/src/main/java/com/k2fsa/sherpa/onnx/`

pointing at the new `.kt` file. The Android AAR packages `kotlin-api` sources
through those symlinks; a missing link means the class is absent from the AAR.

Existing links look like:

```text
ForcedAligner.kt -> ../../../../../../../../../../sherpa-onnx/kotlin-api/ForcedAligner.kt
```

## Python notes

- Install with `python setup.py install` or `pip install .`.
- Extra CMake flags: `SHERPA_ONNX_CMAKE_ARGS`.
- Format with `python -m black <file>` (88 columns); keep
  `python -m black --check` clean.
- Tests: `sherpa-onnx/python/tests/` (pytest; some need models).

## After binding changes

1. Rebuild with the binding-relevant CMake options (for example
   `SHERPA_ONNX_ENABLE_PYTHON=ON`, `SHERPA_ONNX_ENABLE_JNI=ON`).
2. Run the closest example under the matching `*-examples` directory.
3. For C++ files, run `./scripts/check_style_cpplint.sh 1` on uncommitted
   changes before finishing.
