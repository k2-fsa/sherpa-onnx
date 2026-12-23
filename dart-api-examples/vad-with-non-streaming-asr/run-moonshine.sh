#!/usr/bin/env bash

set -ex

dart pub get

if [ ! -f ./sherpa-onnx-moonshine-tiny-en-int8/tokens.txt ]; then
  curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-moonshine-tiny-en-int8.tar.bz2
  tar xvf sherpa-onnx-moonshine-tiny-en-int8.tar.bz2
  rm sherpa-onnx-moonshine-tiny-en-int8.tar.bz2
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
  ./bin/moonshine.dart \
  "$vad_option" "./$vad_model" \
  --preprocessor ./sherpa-onnx-moonshine-tiny-en-int8/preprocess.onnx \
  --encoder ./sherpa-onnx-moonshine-tiny-en-int8/encode.int8.onnx \
  --uncached-decoder ./sherpa-onnx-moonshine-tiny-en-int8/uncached_decode.int8.onnx \
  --cached-decoder ./sherpa-onnx-moonshine-tiny-en-int8/cached_decode.int8.onnx \
  --tokens ./sherpa-onnx-moonshine-tiny-en-int8/tokens.txt \
  --input-wav ./Obama.wav
