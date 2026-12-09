#!/usr/bin/env bash

set -ex

if [ ! -d ../build-macos ]; then
  echo "Please run ../build-macos.sh first!"
  exit 1
fi

if [ ! -d ./vosk-model-small-en-us-0.15-onnx-int8 ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/vosk-model-small-en-us-0.15-onnx-int8.zip
  unzip -o vosk-model-small-en-us-0.15-onnx-int8.zip
  rm vosk-model-small-en-us-0.15-onnx-int8.zip
fi

swiftc \
  -lc++ \
  -I ../build-macos/install/include \
  -import-objc-header ./SherpaOnnx-Bridging-Header.h \
  ./vosk-offline.swift ./SherpaOnnx.swift \
  -L ../build-macos/install/lib/ \
  -l sherpa-onnx-c-api \
  -l onnxruntime \
  -o vosk-offline

strip vosk-offline
export DYLD_LIBRARY_PATH=$PWD/../build-macos/install/lib:$DYLD_LIBRARY_PATH
./vosk-offline
