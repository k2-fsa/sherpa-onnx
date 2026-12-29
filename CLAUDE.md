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
- Before implementing, read comparable existing headers, implementations, and
  build entries. Use their organization and conventions as the starting point.
  A formatter or successful build is not a substitute for this comparison.
- When the user identifies a style or design issue, audit all files in the
  current change for the same issue and fix every applicable occurrence.
  Do not make the user repeat a correction for each struct or function.

## Bindings and configuration

- C# binding code in `scripts/dotnet/` must remain compatible with
  `.NET Standard 2.0` and the package's other older target frameworks. Avoid
  APIs and language features unsupported by those targets; compile the generated
  bindings for all declared target frameworks when local validation is allowed.

- For every feature or API change, update all affected language bindings,
  including public types, exports, parsing, conversion, defaults, and cleanup.
  This applies to all functions and features: ASR, TTS, KWS, VAD, and others.
  Keep assignments in declaration order and check that no fields are skipped.
- New core models need configuration, implementation, dispatch registration,
  and entries in `sherpa-onnx/csrc/CMakeLists.txt`.
- Put each model-specific config in its own `*-model-config.h` and `.cc`,
  included by the aggregate config. Put stream types in their own stream files.
  Use PImpl and filesystem/resource-manager construction paths as in the
  corresponding ASR implementation; document external-weight restrictions.
- Prefix model-specific command-line options with the model name, for example
  `--zipformer-ctc-model`. Update registration, diagnostics, help, and examples
  together. Keep CMake source/test lists and binary package lists alphabetical
  within their existing groups; check `cmake/cmake_extension.py` for new CLIs.
- Share filesystem/resource-manager validation through helpers parameterized by
  lambdas, following `offline-model-config.cc` and `online-model-config.cc`.
  Do not duplicate validation checks or silently ignore the resource manager.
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

- Document every added struct and every member, not only the member singled out
  during review. Explain units, defaults, valid values, boundary conventions,
  special-token counts, partial results, errors, and cancellation where relevant.
- Document reference/view lifetimes, invalidation, ownership, and restrictions
  on mutation during decoding or callbacks. Document callback arguments,
  return values, and caller-owned `void *user_data` lifetimes.
- CLI help must contain copy-and-paste examples using real released model
  paths: a single-line GitHub `wget` URL, `tar xvf`, and one option per line.
  Link the relevant model release page. Do not abbreviate model directories.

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
  related members, following nearby files. In every struct, put a blank line
  between each documented member and the next member so that each field and its
  comment form a separate, readable group.
  Prefer Eigen operations over handwritten element-wise loops when practical.
  `./scripts/check_style_cpplint.sh 1` checks uncommitted changes.
  After changing C++ code, run both `./scripts/check_style_cpplint.sh 1` and
  the clang-tidy check (`cmake` with `CMAKE_EXPORT_COMPILE_COMMANDS=ON`, then
  `cmake --build build --target check`).
- Use `int32_t`/`int64_t` instead of plain `int`. Initialize primitive members
  with `= value` at their declarations. Leave containers and strings to their
  default constructors instead of adding redundant `= {}` initializers.
  Reset an existing result with `= {};` when all fields need their defaults.
- In `ToString()`, use separate `os <<` statements for the type name and each
  field, in declaration order. Put blank lines after the stream declaration
  and before the return, as in existing config files.
- In out-of-line definitions, show declared default arguments as comments,
  for example `void *user_data /*= nullptr*/`; keep actual defaults in headers.
- Quote paths in diagnostics, for example `"Model '%s' does not exist"`.
- Reuse `text-utils.h` and other existing helpers before writing equivalents.
  Use `std::string_view` for temporary slices and `std::move()` for ownership
  transfers only when lifetimes and later uses permit. Preserve return-value
  optimization; do not add `std::move()` to local return values unnecessarily.
- Before reporting completion, review the complete diff, including untracked
  files, against these rules and the chosen existing examples. Check braces,
  blank lines, file organization, all struct members, manager overloads,
  default comments, quoted diagnostics, and build/package registration.
  Do not claim that lint or formatting proves the code follows repository style.
