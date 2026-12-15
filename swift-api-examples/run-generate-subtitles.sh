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
  echo "Please download the pre-trained model for testing."
  echo "You can refer to"
  echo ""
  echo "https://k2-fsa.github.io/sherpa/onnx/pretrained_models/whisper/tiny.en.html"
  echo ""
  echo "for help"

  wget -q https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-tiny.en.tar.bz2
  tar xvf sherpa-onnx-whisper-tiny.en.tar.bz2
  rm sherpa-onnx-whisper-tiny.en.tar.bz2
  ls -lh sherpa-onnx-whisper-tiny.en
fi
if [ ! -f ./silero_vad.onnx ]; then
  echo "downloading silero_vad"
  wget -q https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
fi

if [ ! -e ./generate-subtitles ] || \
  [ ./generate-subtitles.swift -nt ./generate-subtitles ] || \
  [ ./SherpaOnnx.swift -nt ./generate-subtitles ] || \
  [ "$sherpa_onnx_library" -nt ./generate-subtitles ]; then
  swiftc \
    -l "$sherpa_onnx_cxx_library" \
    -I "$sherpa_onnx_install_dir/include" \
    -import-objc-header ./SherpaOnnx-Bridging-Header.h \
    ./generate-subtitles.swift ./SherpaOnnx.swift \
    -L "$sherpa_onnx_install_dir/lib" \
    -l sherpa-onnx-c-api \
    -l onnxruntime \
    -o generate-subtitles

  strip generate-subtitles
else
  echo "./generate-subtitles exists - skip building"
fi

./generate-subtitles "$model_type" "$audio_file"
