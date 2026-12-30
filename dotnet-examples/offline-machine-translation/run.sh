#!/usr/bin/env bash

set -ex

if [ ! -e ./sherpa-onnx-voxnexus-mt-0.6b-int4/shared_weights.data ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/mt-models/sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
  tar xvf sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
  rm sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
fi

dotnet run -- "$@"
