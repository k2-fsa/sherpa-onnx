#!/usr/bin/env bash

set -ex

source ./setup.sh

if [ ! -f ./sherpa-onnx-spleeter-2stems-fp16/vocals.fp16.onnx ]; then
  curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/source-separation-models/sherpa-onnx-spleeter-2stems-fp16.tar.bz2
  tar xjf sherpa-onnx-spleeter-2stems-fp16.tar.bz2
  rm sherpa-onnx-spleeter-2stems-fp16.tar.bz2
fi

if [ ! -f ./qi-feng-le-zh.wav ]; then
  curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/source-separation-models/qi-feng-le-zh.wav
fi

if [ ! -e ./source-separation-spleeter ]; then
  swiftc \
    -l "$sherpa_onnx_cxx_library" \
    -I "$sherpa_onnx_install_dir/include" \
    -import-objc-header ./SherpaOnnx-Bridging-Header.h \
    ./source-separation-spleeter.swift ./SherpaOnnx.swift \
    -L "$sherpa_onnx_install_dir/lib" \
    -l sherpa-onnx-c-api \
    -l onnxruntime \
    -o source-separation-spleeter

  strip source-separation-spleeter
else
  echo "./source-separation-spleeter exists - skip building"
fi

./source-separation-spleeter
