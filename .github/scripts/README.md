# GitHub workflow scripts

`select-nightly-native-libs.sh` decides whether language-package CI should
download native libraries from the `nightly` release or build them locally.
It is called by the Java, Kotlin, Go, .NET, Dart, and Swift platform workflows.

The script hashes tracked C, C++, and Objective-C sources and headers under
`sherpa-onnx/csrc/`, `sherpa-onnx/jni/`, and `sherpa-onnx/c-api/`, along with
CMake files, `cmake/`, `toolchains/`, and top-level `build-*.sh` scripts. It
compares that fingerprint with
`sherpa-onnx-nightly-native-source.sha256` in the latest `nightly` release.
Matching fingerprints select the prebuilt libraries. A missing fingerprint or
a mismatch selects a local native build, so manually dispatching a language CI
workflow from any branch is safe.

The `use_nightly` workflow-dispatch input remains a force override. When it is
true, CI downloads nightly libraries even if the fingerprints differ or the
fingerprint asset cannot be fetched.

The nightly workflow publishes the fingerprint after its native archive and
XCFramework jobs succeed. To print the current checkout's fingerprint locally,
run:

```bash
bash .github/scripts/select-nightly-native-libs.sh --print-fingerprint
```

The selector writes the `use_nightly` output to the path in `GITHUB_OUTPUT`, as
expected by GitHub Actions.
