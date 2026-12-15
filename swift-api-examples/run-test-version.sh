#!/usr/bin/env bash

set -ex

source ./setup.sh

if [ ! -e ./test-version ] || [ "$sherpa_onnx_library" -nt ./test-version ]; then
  swiftc \
    "${sherpa_onnx_link_flags[@]}" \
    -I "$sherpa_onnx_install_dir/include" \
    -import-objc-header ./SherpaOnnx-Bridging-Header.h \
    ./test-version.swift ./SherpaOnnx.swift \
    -L "$sherpa_onnx_install_dir/lib" \
    -l sherpa-onnx-c-api \
    -l onnxruntime \
    -o ./test-version
else
  echo "./test-version exists - skip building"
fi

./test-version
