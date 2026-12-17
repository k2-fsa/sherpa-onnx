#!/usr/bin/env bash

set -ex

source ./setup.sh

if [ ! -f ./sherpa-onnx-cohere-transcribe-2.0-nano-int8/cohere-encoder.int8.onnx ]; then
  echo "Please download the pre-trained model for testing."
  echo "You can refer to"
  echo ""
  echo "https://k2-fsa.github.io/sherpa/onnx/cohere_transcribe/index.html"
  echo ""
  echo "for help"

  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2
  tar xvf sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2
  rm sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2

  ls -lh sherpa-onnx-cohere-transcribe-2.0-nano-int8
fi

if [ ! -e ./cohere-transcribe ]; then
  swiftc \
    "${sherpa_onnx_link_flags[@]}" \
    -I "$sherpa_onnx_install_dir/include" \
    -import-objc-header ./SherpaOnnx-Bridging-Header.h \
    ./cohere-transcribe.swift ./SherpaOnnx.swift \
    -L "$sherpa_onnx_install_dir/lib" \
    -l sherpa-onnx-c-api \
    -l onnxruntime \
    -o cohere-transcribe
else
  echo "./cohere-transcribe exists - skip building"
fi

./cohere-transcribe
