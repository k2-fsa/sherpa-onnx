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
if [ ! -f ./ten-vad.onnx ]; then
  echo "downloading ten-vad"
  wget -q https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx
fi

if [ ! -e ./generate-subtitles-ten-vad ] || \
  [ ./generate-subtitles.swift -nt ./generate-subtitles-ten-vad ] || \
  [ ./SherpaOnnx.swift -nt ./generate-subtitles-ten-vad ] || \
  [ "$sherpa_onnx_library" -nt ./generate-subtitles-ten-vad ]; then
  swiftc \
    -l "$sherpa_onnx_cxx_library" \
    -I "$sherpa_onnx_install_dir/include" \
    -import-objc-header ./SherpaOnnx-Bridging-Header.h \
    ./generate-subtitles.swift ./SherpaOnnx.swift \
    -L "$sherpa_onnx_install_dir/lib" \
    -l sherpa-onnx-c-api \
    -l onnxruntime \
    -o generate-subtitles-ten-vad

  strip generate-subtitles-ten-vad
else
  echo "./generate-subtitles-ten-vad exists - skip building"
fi

./generate-subtitles-ten-vad "$model_type" "$audio_file"
