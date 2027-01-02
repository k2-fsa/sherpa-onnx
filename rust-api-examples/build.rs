use std::env;

fn main() {
    // Limit Cargo's rerun tracking to this script so downloaded model files
    // in rust-api-examples/ are not scanned on every build.
    println!("cargo:rerun-if-changed=build.rs");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let shared_enabled = env::var_os("CARGO_FEATURE_SHARED").is_some();

    if !shared_enabled && !matches!(target_os.as_str(), "android" | "ios") {
        return;
    }

    // Cargo does not propagate `cargo:rustc-link-arg` from dependency crates
    // (such as `sherpa-onnx-sys`) to downstream packages, so set a relative
    // runtime search path here for the shared libraries copied next to each
    // example binary.
    match target_os.as_str() {
        "linux" | "android" => {
            println!("cargo:rustc-link-arg-examples=-Wl,-rpath,$ORIGIN");
        }
        "macos" | "ios" => {
            println!("cargo:rustc-link-arg-examples=-Wl,-rpath,@loader_path");
        }
        _ => {}
    }
}
