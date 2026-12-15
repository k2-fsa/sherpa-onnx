#!/usr/bin/env bash

set -ex

if [ "$#" -ne 2 ]; then
  echo "Usage: $0 <model-type> <audio.wav>"
  echo "Supported model types: whisper, paraformer, sense_voice"
  exit 1
fi

model_type="$1"
audio_file="$2"

source ./setup.sh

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
  [ "$sherpa_onnx_library" -nt ./generate-subtitles-fire-red-vad ]; then
  swiftc \
    -l "$sherpa_onnx_cxx_library" \
    -I "$sherpa_onnx_install_dir/include" \
    -import-objc-header ./SherpaOnnx-Bridging-Header.h \
    ./generate-subtitles.swift ./SherpaOnnx.swift \
    -L "$sherpa_onnx_install_dir/lib" \
    -l sherpa-onnx-c-api \
    -l onnxruntime \
    -o generate-subtitles-fire-red-vad

  strip generate-subtitles-fire-red-vad
fi

./generate-subtitles-fire-red-vad "$model_type" "$audio_file"
