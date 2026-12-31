#!/usr/bin/env bash
set -euo pipefail

export CGO_ENABLED=1
model=sherpa-onnx-voxnexus-mt-0.6b-int4
if [ ! -d "$model" ]; then
  curl -fSL -O "https://github.com/k2-fsa/sherpa-onnx/releases/download/mt-models/$model.tar.bz2"
  tar xjf "$model.tar.bz2"
  rm "$model.tar.bz2"
fi

go mod tidy
go build
./offline-machine-translation
