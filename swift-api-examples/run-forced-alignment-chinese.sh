#!/usr/bin/env bash

set -ex

source ./setup.sh

# please visit
# https://github.com/k2-fsa/sherpa-onnx/releases/tag/fa-models
# to download more models
if [ ! -f ./zh-aishell3-pinyin/lexicon.txt ]; then
  curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/fa-models/zh-aishell3-pinyin.tar.bz2
  tar xf zh-aishell3-pinyin.tar.bz2
  rm zh-aishell3-pinyin.tar.bz2
fi

if [ ! -e ./forced-alignment-chinese ] || [ "$sherpa_onnx_library" -nt ./forced-alignment-chinese ]; then
  swiftc \
    -l "$sherpa_onnx_cxx_library" \
    -I "$sherpa_onnx_install_dir/include" \
    -import-objc-header ./SherpaOnnx-Bridging-Header.h \
    ./forced-alignment-chinese.swift ./SherpaOnnx.swift \
    -L "$sherpa_onnx_install_dir/lib" \
    -l sherpa-onnx-c-api \
    -l onnxruntime \
    -o ./forced-alignment-chinese

  strip ./forced-alignment-chinese
else
  echo "./forced-alignment-chinese exists - skip building"
fi

./forced-alignment-chinese
