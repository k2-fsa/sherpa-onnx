#!/usr/bin/env bash

set -ex

export CGO_ENABLED=1

if [[ ! -f ./catt_eo_model_onnx/encoder.onnx || ! -f ./catt_eo_model_onnx/decoder.onnx ]]; then
  curl -SL -O https://github.com/abjadai/catt/releases/download/v2/eo_model_onnx.zip
  unzip eo_model_onnx.zip -d catt_eo_model_onnx
  rm eo_model_onnx.zip
fi

go mod tidy
go build

./add-diacritics
