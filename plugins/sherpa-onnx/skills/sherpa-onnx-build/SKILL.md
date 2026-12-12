---
name: sherpa-onnx-build
description: Configure, build, test, and lint sherpa-onnx with CMake, ctest/GoogleTest, pytest, cpplint, and the Python wheel path. Use when building the project, enabling features (tests, Python, GPU, TTS, diarization, NPU backends), running a single test, or formatting/linting touched C++ or Python files.
---

# Build, test, and lint sherpa-onnx

CMake project. Root options are `SHERPA_ONNX_*` (see root `CMakeLists.txt`).
Local `build/` is the usual out-of-tree dir; tests and Python are **OFF** there
by default.

## Configure and build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSHERPA_ONNX_ENABLE_TESTS=ON
cmake --build build --parallel 4
```

Useful options (defaults shown in `CMakeLists.txt`):

| Option | Default | Purpose |
|--------|---------|---------|
| `SHERPA_ONNX_ENABLE_TESTS` | OFF | GoogleTest + ctest |
| `SHERPA_ONNX_ENABLE_PYTHON` | OFF | Python extension |
| `SHERPA_ONNX_ENABLE_GPU` | OFF | ONNX Runtime GPU |
| `SHERPA_ONNX_ENABLE_TTS` | ON | TTS code |
| `SHERPA_ONNX_ENABLE_SPEAKER_DIARIZATION` | ON | Diarization |
| `SHERPA_ONNX_ENABLE_C_API` | ON | C API |
| `SHERPA_ONNX_ENABLE_WEBSOCKET` | ON | Websocket server/client |
| `SHERPA_ONNX_ENABLE_JNI` | OFF | JNI |
| `SHERPA_ONNX_ENABLE_RKNN` / `_QNN` / `_AXERA` / `_AXCL` / `_ASCEND_NPU` | OFF | NPU backends |
| `BUILD_SHARED_LIBS` | OFF | Shared vs static libs. Enabling Python, GPU, or DirectML forces it ON. |

Cross-compile / platform builds use top-level `build-*.sh` scripts (Android,
iOS, WASM, aarch64, riscv64, RKNN, HarmonyOS, macOS, etc.). Prefer those over
hand-rolling toolchains when targeting those platforms.

Dependencies under `cmake/` are fetched at configure time (onnxruntime,
kaldi-native-fbank, …).

## C++ tests (GoogleTest)

Built only with `SHERPA_ONNX_ENABLE_TESTS=ON`. Each `*-test.cc` listed in
`sherpa_onnx_test_srcs` in `sherpa-onnx/csrc/CMakeLists.txt` becomes its own
executable (name = filename without `.cc`) and is registered with ctest.

```bash
cd build
ctest -R circular-buffer-test --output-on-failure
# Or run the binary directly (check build/bin or build/sherpa-onnx/csrc):
./bin/circular-buffer-test --gtest_filter='CircularBuffer.Push'
cd ..
```

When adding a test, append the new `*-test.cc` to `sherpa_onnx_test_srcs` in
`sherpa-onnx/csrc/CMakeLists.txt` (some entries are gated on TTS or speaker
diarization options).

## Python install and tests

```bash
python setup.py install
# or
pip install .
```

Pass extra CMake flags through `SHERPA_ONNX_CMAKE_ARGS`. Package version comes
from `SHERPA_ONNX_VERSION` in the root `CMakeLists.txt`.

Python tests live in `sherpa-onnx/python/tests/` (pytest style; some need
downloaded models).

After editing Python, format with black (88-column default):

```bash
python -m black <file>
python -m black --check <file>
```

## Lint (C++)

cpplint **2.0.2** via:

```bash
./scripts/check_style_cpplint.sh      # last commit
./scripts/check_style_cpplint.sh 1    # uncommitted changes
./scripts/check_style_cpplint.sh 2    # selected source dirs
```

Mode `2` checks selected directories (`*.h`/`*.cc` under
`cxx-api-examples-ignored`, `c-api-examples-ignored`, `sherpa-onnx/csrc`,
`sherpa-onnx/python`, `scripts/node-addon-api/src`, `sherpa-onnx/jni`,
`sherpa-onnx/c-api`, plus `*.cc` under
`harmony-os/SherpaOnnxHar/sherpa_onnx/src/main/cpp`); it does not cover
the whole repo (e.g. `cxx-api-examples` is excluded).

Mode `1` uses `git status -uno`, so untracked files are skipped. Stage
new C++ files (`git add`) before running it, or they will not be checked.

Config: `CPPLINT.cfg`. CI: `.github/workflows/style_check.yaml`.

Header guards: `SHERPA_ONNX_CSRC_<NAME>_H_`. New headers need a
`// sherpa-onnx/csrc/<file>` path comment plus the copyright header used in
sibling files.

## CLI binaries

Core executables are under `sherpa-onnx/csrc/` (`sherpa-onnx.cc`,
`sherpa-onnx-offline.cc`, `*-microphone*.cc`, websocket servers, …). See
`sherpa-onnx/csrc/README.md` for what each binary does.
