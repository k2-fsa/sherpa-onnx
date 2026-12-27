#!/usr/bin/env bash

set -ex

export CGO_ENABLED=1

if [ ! -f ./silero_vad.onnx ] && [ ! -f ./ten-vad.onnx ] && [ ! -f ./fire_red_vad.onnx ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
fi

go mod tidy
go build
./vad "$@"
