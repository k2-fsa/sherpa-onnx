#!/usr/bin/env bash

set -ex

source ./setup.sh

if [ ! -d ./vosk-model-small-en-us-0.15-onnx-int8 ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/vosk-model-small-en-us-0.15-onnx-int8.zip
  unzip -o vosk-model-small-en-us-0.15-onnx-int8.zip
  rm vosk-model-small-en-us-0.15-onnx-int8.zip
fi

swiftc \
  "${sherpa_onnx_link_flags[@]}" \
  -I "$sherpa_onnx_install_dir/include" \
  -import-objc-header ./SherpaOnnx-Bridging-Header.h \
  ./vosk-offline.swift ./SherpaOnnx.swift \
  -L "$sherpa_onnx_install_dir/lib" \
  -l sherpa-onnx-c-api \
  -l onnxruntime \
  -o vosk-offline

./vosk-offline
