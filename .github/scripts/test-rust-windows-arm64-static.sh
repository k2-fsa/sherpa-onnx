#!/usr/bin/env bash
set -euo pipefail

# Test the actual Rust release archive, not loose build-tree libraries. Referencing
# the recognizer pulls in the C++ core; a version-only probe misses STL helpers.
version=$(sed -n 's/^set(SHERPA_ONNX_VERSION "\([^"]*\)").*/\1/p' CMakeLists.txt)
archive="sherpa-onnx-v${version}-win-arm64-static-MT-Release-lib"
test_dir=$(mktemp -d "$PWD/rust-arm64-link-test.XXXXXX")
tar -xf "${archive}.tar.bz2" -C "$test_dir"
export SHERPA_ONNX_LIB_DIR=$(cygpath -m "$test_dir/$archive/lib")
linker=$(cygpath -u "${VCToolsInstallDir}bin\\HostX64\\ARM64\\link.exe")
test -f "$linker"
export CARGO_TARGET_AARCH64_PC_WINDOWS_MSVC_LINKER=$(cygpath -m "$linker")
export CARGO_TARGET_DIR=$(cygpath -m "$test_dir/target")

mkdir -p "$test_dir/src"
# Cargo accepts forward slashes on Windows, including drive-letter paths.
sys_crate=$(cygpath -m "$PWD/sherpa-onnx/rust/sherpa-onnx-sys")
cat > "$test_dir/Cargo.toml" <<EOF
[package]
name = "sherpa-onnx-arm64-static-link-test"
version = "0.0.0"
edition = "2021"

[dependencies]
sherpa-onnx-sys = { path = "$sys_crate" }
EOF

cat > "$test_dir/src/main.rs" <<'EOF'
fn main() {
    std::hint::black_box(sherpa_onnx_sys::SherpaOnnxCreateOfflineRecognizer);
    let version = unsafe { std::ffi::CStr::from_ptr(sherpa_onnx_sys::SherpaOnnxGetVersionStr()) };
    let version = version.to_str().expect("invalid version string");
    assert!(!version.is_empty());
    println!("sherpa-onnx {version}");
}
EOF

# Run on the ARM64 runner as well as linking with the pinned compiler libraries.
cargo run --manifest-path "$test_dir/Cargo.toml" \
  --target aarch64-pc-windows-msvc --release
