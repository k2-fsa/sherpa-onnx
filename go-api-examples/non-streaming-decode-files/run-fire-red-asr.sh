#!/usr/bin/env bash

set -ex

export CGO_ENABLED=1

if [ ! -f ./sherpa-onnx-fire-red-asr-large-zh_en-2025-02-16/encoder.int8.onnx ]; then
  archive=sherpa-onnx-fire-red-asr-large-zh_en-2025-02-16.tar.bz2
  curl -SL --fail --retry 10 --retry-all-errors --retry-delay 5 \
    --retry-max-time 1800 --continue-at - -o "$archive" \
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$archive"
  tar xvf "$archive"
  rm "$archive"
  ls -lh sherpa-onnx-fire-red-asr-large-zh_en-2025-02-16
fi

go mod tidy
go build

./non-streaming-decode-files \
  --fire-red-asr-encoder=./sherpa-onnx-fire-red-asr-large-zh_en-2025-02-16/encoder.int8.onnx \
  --fire-red-asr-decoder=./sherpa-onnx-fire-red-asr-large-zh_en-2025-02-16/decoder.int8.onnx \
  --tokens=./sherpa-onnx-fire-red-asr-large-zh_en-2025-02-16/tokens.txt \
  ./sherpa-onnx-fire-red-asr-large-zh_en-2025-02-16/test_wavs/0.wav

