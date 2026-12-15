#!/usr/bin/env bash

set -ex

source ./setup.sh

# please visit
# https://github.com/k2-fsa/sherpa-onnx/releases/tag/fa-models
# to download more models
if [ ! -f ./english-mfa-v3.1.0/lexicon.txt ]; then
  curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/fa-models/english-mfa-v3.1.0.tar.bz2
  tar xf english-mfa-v3.1.0.tar.bz2
  rm english-mfa-v3.1.0.tar.bz2
fi

if [ ! -e ./forced-alignment-english ] || [ "$sherpa_onnx_library" -nt ./forced-alignment-english ]; then
  swiftc \
    -l "$sherpa_onnx_cxx_library" \
    -I "$sherpa_onnx_install_dir/include" \
    -import-objc-header ./SherpaOnnx-Bridging-Header.h \
    ./forced-alignment-english.swift ./SherpaOnnx.swift \
    -L "$sherpa_onnx_install_dir/lib" \
    -l sherpa-onnx-c-api \
    -l onnxruntime \
    -o ./forced-alignment-english

  strip ./forced-alignment-english
else
  echo "./forced-alignment-english exists - skip building"
fi

./forced-alignment-english
