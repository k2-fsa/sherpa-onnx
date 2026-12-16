#!/usr/bin/env bash

set -ex

if [ ! -f ./vosk-model-small-en-us-0.15-onnx-int8/am/final.int8.onnx ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/vosk-model-small-en-us-0.15-onnx-int8.zip
  unzip -o vosk-model-small-en-us-0.15-onnx-int8.zip
  rm vosk-model-small-en-us-0.15-onnx-int8.zip
fi

go mod tidy
go build -o non-streaming-vosk-decode-files
./non-streaming-vosk-decode-files
