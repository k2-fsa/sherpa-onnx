#!/usr/bin/env bash

set -ex

source ./setup.sh

if [ ! -d ./sherpa-onnx-voxlock-int8 ]; then
  curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/sherpa-onnx-voxlock-int8.tar.bz2
  tar xvf sherpa-onnx-voxlock-int8.tar.bz2
  rm sherpa-onnx-voxlock-int8.tar.bz2
fi

if [ ! -e ./online-speech-enhancement-voxlock-with-voice-sample ]; then
  swiftc \
    -l "$sherpa_onnx_cxx_library" \
    -I "$sherpa_onnx_install_dir/include" \
    -import-objc-header ./SherpaOnnx-Bridging-Header.h \
    ./online-speech-enhancement-voxlock-with-voice-sample.swift ./SherpaOnnx.swift \
    -L "$sherpa_onnx_install_dir/lib" \
    -l sherpa-onnx-c-api \
    -l onnxruntime \
    -o online-speech-enhancement-voxlock-with-voice-sample

  strip online-speech-enhancement-voxlock-with-voice-sample
else
  echo "./online-speech-enhancement-voxlock-with-voice-sample  exists - skip building"
fi

./online-speech-enhancement-voxlock-with-voice-sample

mkdir -p wav/online-speech-enhancement-voxlock-with-voice-sample
mv voxlock-enhanced-online-with-voice-sample-16k.wav wav/online-speech-enhancement-voxlock-with-voice-sample/
cp sherpa-onnx-voxlock-int8/test_wavs/en-combined.wav sherpa-onnx-voxlock-int8/test_wavs/en-voice-sample-f.wav wav/online-speech-enhancement-voxlock-with-voice-sample/
