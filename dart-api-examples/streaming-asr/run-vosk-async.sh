#!/usr/bin/env bash

set -ex

dart pub get

if [ ! -d ./vosk-model-small-en-us-0.15-onnx-int8 ]; then
  tmp_dir=$(mktemp -d ./vosk-model.XXXXXX)
  trap 'rm -rf "$tmp_dir"' EXIT INT TERM
  curl -fSL -o "$tmp_dir/vosk-model-small-en-us-0.15-onnx-int8.zip" \
    https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/vosk-model-small-en-us-0.15-onnx-int8.zip
  unzip -q "$tmp_dir/vosk-model-small-en-us-0.15-onnx-int8.zip" -d "$tmp_dir"
  mv "$tmp_dir/vosk-model-small-en-us-0.15-onnx-int8" ./vosk-model-small-en-us-0.15-onnx-int8
  rm -rf "$tmp_dir"
  trap - EXIT INT TERM
fi

dart run ./bin/vosk-async.dart
