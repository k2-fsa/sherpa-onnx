#!/usr/bin/env bash

set -ex

if [ "$#" -ne 2 ]; then
  echo "Usage: $0 <model-type> <audio.wav>"
  echo "Supported model types: whisper, paraformer, sense_voice"
  exit 1
fi

model_type="$1"
audio_file="$2"

if [ ! -d ../build-macos ]; then
  echo "Please run ../build-macos.sh first!"
  exit 1
fi

if [ ! -d ./sherpa-onnx-whisper-tiny.en ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-tiny.en.tar.bz2
  tar xf sherpa-onnx-whisper-tiny.en.tar.bz2
  rm sherpa-onnx-whisper-tiny.en.tar.bz2
fi

if [ ! -f ./fire_red_vad.onnx ]; then
  curl -fSL -o fire_red_vad.onnx \
    https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx
fi

if [ ! -e ./generate-subtitles-fire-red-vad ] || \
  [ ./generate-subtitles.swift -nt ./generate-subtitles-fire-red-vad ] || \
  [ ./SherpaOnnx.swift -nt ./generate-subtitles-fire-red-vad ] || \
  [ ../build-macos/install/lib/libsherpa-onnx-c-api.a -nt ./generate-subtitles-fire-red-vad ]; then
  swiftc \
    -lc++ \
    -I ../build-macos/install/include \
    -import-objc-header ./SherpaOnnx-Bridging-Header.h \
    ./generate-subtitles.swift ./SherpaOnnx.swift \
    -L ../build-macos/install/lib/ \
    -l sherpa-onnx-c-api \
    -l onnxruntime \
    -o generate-subtitles-fire-red-vad

  strip generate-subtitles-fire-red-vad
fi

export DYLD_LIBRARY_PATH=$PWD/../build-macos/install/lib:$DYLD_LIBRARY_PATH
./generate-subtitles-fire-red-vad "$model_type" "$audio_file"
