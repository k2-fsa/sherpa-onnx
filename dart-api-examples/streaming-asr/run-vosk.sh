#!/usr/bin/env bash

set -ex

dart pub get

if [ ! -d ./vosk-model-small-en-us-0.15-onnx-int8 ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/vosk-model-small-en-us-0.15-onnx-int8.zip
  unzip vosk-model-small-en-us-0.15-onnx-int8.zip
  rm vosk-model-small-en-us-0.15-onnx-int8.zip
fi

dart run ./bin/vosk.dart
