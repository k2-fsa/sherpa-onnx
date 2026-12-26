#!/usr/bin/env bash

set -e

source ./setup.sh

if [ ! -f ./sherpa-onnx-voxnexus-mt-0.6b-int4/encoder.onnx ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/mt-models/sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
  tar xvf sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
  rm sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
fi

java \
  -Dsherpa_onnx.native.path=$PWD/../build/lib \
  -cp ../sherpa-onnx/java-api/target/sherpa-onnx-jvm-*.jar \
  OfflineMachineTranslationExample.java
