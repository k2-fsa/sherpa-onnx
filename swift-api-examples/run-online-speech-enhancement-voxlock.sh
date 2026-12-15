#!/usr/bin/env bash

set -ex

source ./setup.sh

if [ ! -d ./sherpa-onnx-voxlock-int8 ]; then
  curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/sherpa-onnx-voxlock-int8.tar.bz2
  tar xvf sherpa-onnx-voxlock-int8.tar.bz2
  rm sherpa-onnx-voxlock-int8.tar.bz2
fi

if [ ! -e ./online-speech-enhancement-voxlock ]; then
  swiftc \
    -l "$sherpa_onnx_cxx_library" \
    -I "$sherpa_onnx_install_dir/include" \
    -import-objc-header ./SherpaOnnx-Bridging-Header.h \
    ./online-speech-enhancement-voxlock.swift ./SherpaOnnx.swift \
    -L "$sherpa_onnx_install_dir/lib" \
    -l sherpa-onnx-c-api \
    -l onnxruntime \
    -o online-speech-enhancement-voxlock

  strip online-speech-enhancement-voxlock
else
  echo "./online-speech-enhancement-voxlock  exists - skip building"
fi

./online-speech-enhancement-voxlock

mkdir -p wav/online-speech-enhancement-voxlock
mv voxlock-enhanced-online-16k.wav wav/online-speech-enhancement-voxlock/
cp sherpa-onnx-voxlock-int8/test_wavs/en-combined.wav wav/online-speech-enhancement-voxlock/
