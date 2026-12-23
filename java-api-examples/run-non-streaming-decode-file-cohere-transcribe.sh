#!/usr/bin/env bash

set -e

source ./setup.sh

if [ ! -f ./sherpa-onnx-cohere-transcribe-2.0-nano-int8/cohere-encoder.int8.onnx ]; then
  curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2
  tar xvf sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2
  rm sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2
  ls -lh sherpa-onnx-cohere-transcribe-2.0-nano-int8
fi

java \
  -Dsherpa_onnx.native.path=$PWD/../build/lib \
  -cp ../sherpa-onnx/java-api/target/sherpa-onnx-jvm-*.jar \
  NonStreamingDecodeFileCohereTranscribe.java
