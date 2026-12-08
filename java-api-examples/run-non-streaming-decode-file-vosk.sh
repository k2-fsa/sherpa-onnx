#!/usr/bin/env bash

set -e

source ./setup.sh

if [ ! -f vosk-model-small-en-us-0.15-onnx-int8/am/final.int8.onnx ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/vosk-model-small-en-us-0.15-onnx-int8.zip
  unzip -o vosk-model-small-en-us-0.15-onnx-int8.zip
  rm vosk-model-small-en-us-0.15-onnx-int8.zip
fi

java \
  -Dsherpa_onnx.native.path=$PWD/../build/lib \
  -cp ../sherpa-onnx/java-api/target/sherpa-onnx-jvm-*.jar \
  NonStreamingDecodeFileVosk.java
