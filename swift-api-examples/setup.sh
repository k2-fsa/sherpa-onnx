#!/usr/bin/env bash

# Source this from run-*.sh to select the native build and runtime libraries.
case "$(uname -s)" in
  Darwin)
    sherpa_onnx_install_dir="$PWD/../build-macos/install"
    sherpa_onnx_library="$sherpa_onnx_install_dir/lib/libsherpa-onnx-c-api.a"
    # Nightly provides shared libraries; build-macos.sh provides a static archive.
    if [ -f "$sherpa_onnx_install_dir/lib/libsherpa-onnx-c-api.dylib" ]; then
      sherpa_onnx_library="$sherpa_onnx_install_dir/lib/libsherpa-onnx-c-api.dylib"
    fi
    sherpa_onnx_link_flags=(-l c++)
    sherpa_onnx_build_script=build-macos.sh
    export DYLD_LIBRARY_PATH="$sherpa_onnx_install_dir/lib:${DYLD_LIBRARY_PATH:-}"
    ;;
  Linux)
    sherpa_onnx_install_dir="$PWD/../build-linux-swift/install"
    sherpa_onnx_library="$sherpa_onnx_install_dir/lib/libsherpa-onnx-c-api.so"
    sherpa_onnx_link_flags=(-l stdc++)
    sherpa_onnx_build_script=build-linux-swift.sh
    export LD_LIBRARY_PATH="$sherpa_onnx_install_dir/lib:${LD_LIBRARY_PATH:-}"
    ;;
  MINGW*|MSYS*)
    sherpa_onnx_install_dir="$PWD/../build-windows-swift/install"
    sherpa_onnx_library="$sherpa_onnx_install_dir/lib/sherpa-onnx-c-api.lib"
    sherpa_onnx_link_flags=(-use-ld=lld)
    sherpa_onnx_build_script=build-windows-swift.sh
    export PATH="$sherpa_onnx_install_dir/lib:$sherpa_onnx_install_dir/bin:$PATH"
    ;;
  *)
    echo "Unsupported platform: $(uname -s)"
    exit 1
    ;;
esac

if [ ! -f "$sherpa_onnx_library" ]; then
  echo "Please run ../$sherpa_onnx_build_script first!"
  exit 1
fi

case "$(uname -s)" in
  MINGW*|MSYS*)
    # Load the matching DLLs before any older ONNX Runtime in System32.
    cp "$sherpa_onnx_install_dir/lib/"*.dll .
    ;;
esac
