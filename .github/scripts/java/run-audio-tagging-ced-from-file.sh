#!/usr/bin/env bash
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

set -e

if [ ! -f ./sherpa-onnx-ced-mini-audio-tagging-2024-04-19/model.int8.onnx ]; then
  curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/audio-tagging-models/sherpa-onnx-ced-mini-audio-tagging-2024-04-19.tar.bz2
  tar xvf sherpa-onnx-ced-mini-audio-tagging-2024-04-19.tar.bz2
  rm sherpa-onnx-ced-mini-audio-tagging-2024-04-19.tar.bz2
fi

"$repo_root/.github/scripts/java/run-example.sh" AudioTaggingCEDFromFile
