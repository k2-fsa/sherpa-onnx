#!/usr/bin/env bash

set -ex

if [ "$#" -ne 1 ]; then
  echo "Usage: $0 <audio.wav>"
  exit 1
fi

audio_file="$1"

if [ ! -d ../build-macos ]; then
  echo "Please run ../build-macos.sh first!"
  exit 1
fi

if [ ! -d ./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17 ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
  tar xf sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
  rm sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
fi

if [ ! -f ./silero_vad.onnx ]; then
  curl -fSL -o silero_vad.onnx \
    https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
fi

if [ ! -e ./vad-asr-sense-voice ] || \
  [ ./generate-subtitles.swift -nt ./vad-asr-sense-voice ] || \
  [ ./SherpaOnnx.swift -nt ./vad-asr-sense-voice ] || \
  [ ../build-macos/install/lib/libsherpa-onnx-c-api.a -nt ./vad-asr-sense-voice ]; then
  swiftc \
    -lc++ \
    -I ../build-macos/install/include \
    -import-objc-header ./SherpaOnnx-Bridging-Header.h \
    ./generate-subtitles.swift ./SherpaOnnx.swift \
    -L ../build-macos/install/lib/ \
    -l sherpa-onnx-c-api \
    -l onnxruntime \
    -o vad-asr-sense-voice

  strip vad-asr-sense-voice
fi

export DYLD_LIBRARY_PATH=$PWD/../build-macos/install/lib:$DYLD_LIBRARY_PATH
./vad-asr-sense-voice sense_voice "$audio_file"
