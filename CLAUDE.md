# Repository guidance

sherpa-onnx has a C++ core in `sherpa-onnx/csrc/`, language bindings, and
per-language examples. Follow nearby code and keep changes within the task.

## Working rules

- Re-read the current `todo.md` when asked to work on it.
- Do not commit or push unless requested. Stage only task-related files.
- Always use braces for `if`, `for`, and `while` statements, including single-line
  bodies.
- Follow existing examples; use fixed model/audio paths unless arguments are
  requested. Update existing READMEs rather than adding new ones unnecessarily.
- Keep model, token, and audio paths as single string literals in examples;
  do not split a path across adjacent literals. If a long path would be
  reformatted, surround that small block with `clang-format off` and
  `clang-format on`.
- Run new CI tests first after setup/version checks; avoid unrelated job waits.
- Respect requests to leave testing to CI. Otherwise run focused checks and
  report what was actually tested.

## Bindings and configuration

- For every feature or API change, update all affected language bindings,
  including public types, exports, parsing, conversion, defaults, and cleanup.
  This applies to all functions and features: ASR, TTS, KWS, VAD, and others.
  Keep assignments in declaration order and check that no fields are skipped.
- New core models need configuration, implementation, dispatch registration,
  and entries in `sherpa-onnx/csrc/CMakeLists.txt`.
- Node.js addon sources in `scripts/node-addon-api/src/` are symlinks to
  `harmony-os/SherpaOnnxHar/sherpa_onnx/src/main/cpp/`. Update and stage the
  actual shared sources. Also update:
  - `scripts/node-addon-api/lib/types.js`;
  - all affected ETS classes under
    `harmony-os/SherpaOnnxHar/sherpa_onnx/src/main/ets/components/`;
  - public exports in `harmony-os/SherpaOnnxHar/sherpa_onnx/Index.ets`.
  Keep property names consistent and document filesystem/resource-manager limits.
- WASM JavaScript manually packs C structs: update allocation sizes, offsets,
  cleanup, and size assertions when changing shared C configurations.
- When adding or changing a JavaScript wrapper under `wasm/`, update the Flutter
  Web package when it consumes that wrapper: add its asset to
  `flutter/sherpa_onnx_web/pubspec.yaml`, create its asset link in
  `build-flutter-web-wasm.sh`, load it in
  `flutter/sherpa_onnx_web/lib/sherpa_onnx_web.dart` in dependency order, and
  update custom Flutter Web workers that load wrappers directly. Check whether
  the wrapper depends on shared scripts such as
  `wasm/nodejs/sherpa-onnx-online-stream.js` and bundle/load those as well.
- New shared Kotlin files need symlinks in every affected Android app/AAR
  and example source set; update explicit Kotlin compilation lists too.

## API documentation

For public C/C++ API or model changes, update header Doxygen comments, the
relevant `sherpa-onnx/c-api/docs/*.dox` guide, and example links in
`sherpa-onnx/c-api/mainpage.md` and existing example READMEs. When local validation
is allowed and Doxygen is available, run `doxygen Doxyfile` from
`sherpa-onnx/c-api/`; check new warnings and do not stage generated HTML.

## Build and style

- CMake options are in the root `CMakeLists.txt`; inspect the existing build
  configuration before reusing `build/`. Platform builds use `build-*.sh`.
- When updating ONNX Runtime, inspect the relevant tagged release metadata for
  both `microsoft/onnxruntime` and `csukuangfj/onnxruntime-libs` without
  downloading library archives. Update only platforms and variants that have a
  matching release asset, and use each asset's published SHA-256 digest in
  CMake `URL_HASH` values. Also check `Package.swift`, `cmake/`, platform
  `build-*.sh` defaults, CUDA build and wheel matrix generators, and CI version
  matrices. Keep older pins for variants without a matching release asset and
  verify that URLs, archive names, hashes, and extracted directory names agree.
- Typical native build: `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release`, then
  `cmake --build build -j 6`. C++ tests require `SHERPA_ONNX_ENABLE_TESTS=ON`;
  register new tests in `sherpa_onnx_test_srcs` and run focused `ctest -R` checks.
- Python: `pip install .`; pass CMake options through `SHERPA_ONNX_CMAKE_ARGS`.
  Tests live in `sherpa-onnx/python/tests/`; format Python with Black (88 columns).
- When adding/changing static libraries, update CMake install/link rules, Apple
  archive lists (`build-ios*.sh`, `build-macos*.sh`), static pkg-config templates,
  C example Makefiles, Pascal/Rust link lists, and MFC dependency props. Keep
  dependencies after their users; check registration objects survive static linking.
  Search the whole repo for other link/package lists, including CI.
- Follow existing C/C++ formatting, header guards, and copyright headers.
  Use blank lines generously to separate logical steps, branches, and groups of
  related members, following nearby files.
  Prefer Eigen operations over handwritten element-wise loops when practical.
  `./scripts/check_style_cpplint.sh 1` checks uncommitted changes.
  After changing C++ code, run both `./scripts/check_style_cpplint.sh 1` and
  the clang-tidy check (`cmake` with `CMAKE_EXPORT_COMPILE_COMMANDS=ON`, then
  `cmake --build build --target check`).
