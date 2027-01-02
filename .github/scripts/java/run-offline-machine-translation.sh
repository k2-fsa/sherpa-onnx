#!/usr/bin/env bash
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

set -e

if [ ! -f ./sherpa-onnx-voxnexus-mt-0.6b-int4/encoder.onnx ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/mt-models/sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
  tar xvf sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
  rm sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
fi

"$repo_root/.github/scripts/java/run-example.sh" OfflineMachineTranslationExample
