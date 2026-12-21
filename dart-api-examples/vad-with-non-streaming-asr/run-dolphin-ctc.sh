#!/usr/bin/env bash

set -ex

dart pub get

if [ ! -f ./sherpa-onnx-dolphin-base-ctc-multi-lang-int8-2025-04-02/model.int8.onnx ]; then
  curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-dolphin-base-ctc-multi-lang-int8-2025-04-02.tar.bz2
  tar xvf sherpa-onnx-dolphin-base-ctc-multi-lang-int8-2025-04-02.tar.bz2
  rm sherpa-onnx-dolphin-base-ctc-multi-lang-int8-2025-04-02.tar.bz2
  ls -lh sherpa-onnx-dolphin-base-ctc-multi-lang-int8-2025-04-02
fi

if [ ! -f ./lei-jun-test.wav ]; then
  curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/lei-jun-test.wav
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
  ./bin/dolphin-ctc.dart \
  "$vad_option" "./$vad_model" \
  --model ./sherpa-onnx-dolphin-base-ctc-multi-lang-int8-2025-04-02/model.int8.onnx \
  --tokens ./sherpa-onnx-dolphin-base-ctc-multi-lang-int8-2025-04-02/tokens.txt \
  --input-wav ./lei-jun-test.wav
