#!/usr/bin/env bash

set -ex

arch=x64
if [ "${RUNNER_ARCH:-X64}" = ARM64 ]; then
  arch=ARM64
fi

cmake -S . -B build-windows-swift \
  -G "Visual Studio 18 2026" \
  -A "$arch" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PWD/build-windows-swift/install" \
  -DBUILD_SHARED_LIBS=ON \
  -DSHERPA_ONNX_USE_STATIC_CRT=OFF \
  -DSHERPA_ONNX_ENABLE_BINARY=OFF \
  -DSHERPA_ONNX_BUILD_C_API_EXAMPLES=OFF \
  -DSHERPA_ONNX_ENABLE_PYTHON=OFF \
  -DSHERPA_ONNX_ENABLE_TESTS=OFF \
  -DSHERPA_ONNX_ENABLE_CHECK=OFF \
  -DSHERPA_ONNX_ENABLE_PORTAUDIO=OFF \
  -DSHERPA_ONNX_ENABLE_JNI=OFF \
  -DSHERPA_ONNX_ENABLE_C_API=ON \
  -DSHERPA_ONNX_ENABLE_WEBSOCKET=OFF

cmake --build build-windows-swift --config Release --target install --parallel 4
