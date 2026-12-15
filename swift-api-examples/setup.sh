#!/usr/bin/env bash

# Source this from run-*.sh to select the native build and runtime libraries.
case "$(uname -s)" in
  Darwin)
    sherpa_onnx_install_dir="$PWD/../build-macos/install"
    sherpa_onnx_library="$sherpa_onnx_install_dir/lib/libsherpa-onnx-c-api.a"
    sherpa_onnx_cxx_library=c++
    sherpa_onnx_build_script=build-macos.sh
    export DYLD_LIBRARY_PATH="$sherpa_onnx_install_dir/lib:${DYLD_LIBRARY_PATH:-}"
    ;;
  Linux)
    sherpa_onnx_install_dir="$PWD/../build-linux-swift/install"
    sherpa_onnx_library="$sherpa_onnx_install_dir/lib/libsherpa-onnx-c-api.so"
    sherpa_onnx_cxx_library=stdc++
    sherpa_onnx_build_script=build-linux-swift.sh
    export LD_LIBRARY_PATH="$sherpa_onnx_install_dir/lib:${LD_LIBRARY_PATH:-}"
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
