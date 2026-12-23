#!/usr/bin/env bash

set -ex

source ./setup.sh

if [ ! -f ./sherpa-onnx-w2v-bert-ctc-gl-int8-2026-11-20/model.int8.onnx ]; then
  echo "Please download the pre-trained model for testing."
  echo "You can refer to"
  echo ""
  echo "https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models"
  echo ""
  echo "for help"

  curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-w2v-bert-ctc-gl-int8-2026-11-20.tar.bz2
  tar xvf sherpa-onnx-w2v-bert-ctc-gl-int8-2026-11-20.tar.bz2
  rm sherpa-onnx-w2v-bert-ctc-gl-int8-2026-11-20.tar.bz2

  ls -lh sherpa-onnx-w2v-bert-ctc-gl-int8-2026-11-20
fi

if [ ! -e ./w2v-bert-ctc ] || [ "$sherpa_onnx_library" -nt ./w2v-bert-ctc ]; then
  swiftc \
    "${sherpa_onnx_link_flags[@]}" \
    -I "$sherpa_onnx_install_dir/include" \
    -import-objc-header ./SherpaOnnx-Bridging-Header.h \
    ./w2v-bert-ctc.swift ./SherpaOnnx.swift \
    -L "$sherpa_onnx_install_dir/lib" \
    -l sherpa-onnx-c-api \
    -l onnxruntime \
    -o w2v-bert-ctc
else
  echo "./w2v-bert-ctc exists - skip building"
fi

./w2v-bert-ctc
