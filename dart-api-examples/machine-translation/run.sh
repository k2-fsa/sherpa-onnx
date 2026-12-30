#!/usr/bin/env bash

set -ex

dart pub get

# The model is subject to the VoxNexus MT Community License 1.0 and the Gemma
# Terms of Use. Read LICENSE, GEMMA_TERMS, and NOTICE in the model directory.
if [ ! -d ./sherpa-onnx-voxnexus-mt-0.6b-int4 ]; then
  curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/mt-models/sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
  tar xvf sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
  rm sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
fi

dart run ./bin/main.dart
