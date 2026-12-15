#!/usr/bin/env bash

set -ex

source ./setup.sh

if [ ! -f ./sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03/model.int8.onnx ]; then
  echo "Please download the pre-trained model for testing."
  echo "You can refer to"
  echo ""
  echo "https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-ctc/icefall/zipformer.html#sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03-chinese"
  echo ""
  echo "for help"

  curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03.tar.bz2

  tar xvf sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03.tar.bz2
  rm sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03.tar.bz2
  ls -lh sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03
fi

if [ ! -e ./zipformer-ctc-asr ]; then
  swiftc \
    -l "$sherpa_onnx_cxx_library" \
    -I "$sherpa_onnx_install_dir/include" \
    -import-objc-header ./SherpaOnnx-Bridging-Header.h \
    ./zipformer-ctc-asr.swift ./SherpaOnnx.swift \
    -L "$sherpa_onnx_install_dir/lib" \
    -l sherpa-onnx-c-api \
    -l onnxruntime \
    -o zipformer-ctc-asr

  strip zipformer-ctc-asr
else
  echo "./zipformer-ctc-asr exists - skip building"
fi

./zipformer-ctc-asr
