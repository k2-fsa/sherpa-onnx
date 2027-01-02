# sherpa-onnx Rust crate

Safe Rust bindings for the public `sherpa-onnx` inference APIs.

## Setup

For most users, this is enough:

```toml
[dependencies]
sherpa-onnx = "2.0.4"
```

The default Rust configuration uses **static** linking.

If `SHERPA_ONNX_LIB_DIR` is not set, the build script automatically downloads a
matching prebuilt native `-lib` archive from
[GitHub releases](https://github.com/k2-fsa/sherpa-onnx/releases) and uses it
for the build.
The downloader also honors standard proxy environment variables such as
`HTTPS_PROXY`, `HTTP_PROXY`, and `NO_PROXY` (including lowercase variants).

## Windows ARM64 toolset compatibility

Static native libraries must be linked with an MSVC toolset at least as new as
the toolset used to build them. The original v2.0.3 Windows ARM64 static archive
requires MSVC 14.52; MSVC 14.44 and 14.51 can fail with unresolved `__std_*`
STL helper symbols. See [issue #4428](https://github.com/k2-fsa/sherpa-onnx/issues/4428).

If you need to use MSVC 14.44 with v2.0.3, use the shared feature below, or build
the native static libraries with MSVC 14.44 and set `SHERPA_ONNX_LIB_DIR` to the
resulting `install/lib` directory.

The Windows ARM64 release workflow selects MSVC 14.44 (the v143 toolset)
explicitly, using the older toolset installed alongside Visual Studio 2026.
Before publishing the static MT Release archive, CI extracts that archive and
links and runs a Rust program with the same toolset. The probe
references the offline recognizer as well as the version API so it exercises
the C++ core and its bundled dependencies. This does not change archives that
have already been published.

## Use shared libraries

To use **shared** libraries instead of the default static mode:

```toml
[dependencies]
sherpa-onnx = { version = "2.0.4", default-features = false, features = ["shared"] }
```

When shared libraries are used:

- `sherpa-onnx-sys` copies the required shared runtime libraries (`.so`,
  `.dylib`, or `.dll`) next to the generated Cargo binaries and examples
- Windows finds copied DLLs next to the executable automatically
- Linux and macOS: Cargo does not propagate `cargo:rustc-link-arg` from
  dependency crates, so add a `build.rs` in your own binary crate to emit
  `cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN` (Linux/Android) or
  `cargo:rustc-link-arg-bins=-Wl,-rpath,@loader_path` (macOS/iOS) if you want
  executables to find the copied libraries without setting `LD_LIBRARY_PATH` or
  `DYLD_LIBRARY_PATH` (use `rustc-link-arg-examples` for `[[example]]` targets;
  see the advanced guide below for a full `build.rs` snippet)

## Use your own libraries

If you already have native sherpa-onnx libraries, set:

```bash
export SHERPA_ONNX_LIB_DIR=/path/to/sherpa-onnx/lib
```

That override works for both static and shared builds. If it is set, the build
script uses your directory instead of auto-downloading another archive.

## More examples

See:

- [Rust examples README](https://github.com/k2-fsa/sherpa-onnx/blob/master/rust-api-examples/README.md)
- [Rust examples advanced guide](https://github.com/k2-fsa/sherpa-onnx/blob/master/rust-api-examples/for-advanced-users.md)
