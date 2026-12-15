#!/usr/bin/env bash

set -ex

if [ "$#" -ne 1 ]; then
  echo "Usage: $0 <audio.wav>"
  exit 1
fi

audio_file="$1"

source ./setup.sh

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
  [ "$sherpa_onnx_library" -nt ./vad-asr-sense-voice ]; then
  swiftc \
    -l "$sherpa_onnx_cxx_library" \
    -I "$sherpa_onnx_install_dir/include" \
    -import-objc-header ./SherpaOnnx-Bridging-Header.h \
    ./generate-subtitles.swift ./SherpaOnnx.swift \
    -L "$sherpa_onnx_install_dir/lib" \
    -l sherpa-onnx-c-api \
    -l onnxruntime \
    -o vad-asr-sense-voice

  strip vad-asr-sense-voice
fi

./vad-asr-sense-voice sense_voice "$audio_file"
