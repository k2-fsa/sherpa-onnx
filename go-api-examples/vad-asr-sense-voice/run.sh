#!/usr/bin/env bash
set -ex
export CGO_ENABLED=1

if [ ! -f ./silero_vad.onnx ] && [ ! -f ./ten-vad.onnx ] && [ ! -f ./fire_red_vad.onnx ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
fi

model=sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17
if [ ! -f "$model/model.int8.onnx" ]; then
  curl -fSL -O "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$model.tar.bz2"
  tar xvf "$model.tar.bz2"
  rm "$model.tar.bz2"
fi
if [ $# -eq 0 ] && [ ! -f ./lei-jun-test.wav ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/lei-jun-test.wav
fi

go mod tidy
go build
./vad-asr-sense-voice "$@"
