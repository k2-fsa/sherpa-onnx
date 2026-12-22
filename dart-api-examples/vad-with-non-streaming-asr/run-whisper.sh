#!/usr/bin/env bash

set -ex

dart pub get

if [ ! -f ./sherpa-onnx-whisper-tiny.en/tiny.en-tokens.txt ]; then
  curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-tiny.en.tar.bz2

  tar xvf sherpa-onnx-whisper-tiny.en.tar.bz2
  rm sherpa-onnx-whisper-tiny.en.tar.bz2
fi



if [ ! -f ./Obama.wav ]; then
  curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/Obama.wav
fi

case "${1:-silero}" in
  silero) vad_option=--silero-vad; vad_model=silero_vad.onnx ;;
  ten) vad_option=--ten-vad; vad_model=ten-vad.onnx ;;
  fire-red) vad_option=--fire-red-vad; vad_model=fire_red_vad.onnx ;;
  *) echo "Usage: $0 [silero|ten|fire-red]" >&2; exit 1 ;;
esac
if [[ ! -f "./$vad_model" ]]; then
  curl -fSL -O "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$vad_model"
fi

dart run \
  ./bin/whisper.dart \
  "$vad_option" "./$vad_model" \
  --encoder ./sherpa-onnx-whisper-tiny.en/tiny.en-encoder.int8.onnx \
  --decoder ./sherpa-onnx-whisper-tiny.en/tiny.en-decoder.int8.onnx \
  --tokens ./sherpa-onnx-whisper-tiny.en/tiny.en-tokens.txt \
  --input-wav ./Obama.wav
