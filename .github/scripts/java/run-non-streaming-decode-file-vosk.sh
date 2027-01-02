#!/usr/bin/env bash
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

set -e

if [ ! -f vosk-model-small-en-us-0.15-onnx-int8/am/final.int8.onnx ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/vosk-model-small-en-us-0.15-onnx-int8.zip
  unzip -o vosk-model-small-en-us-0.15-onnx-int8.zip
  rm vosk-model-small-en-us-0.15-onnx-int8.zip
fi

"$repo_root/.github/scripts/java/run-example.sh" NonStreamingDecodeFileVosk
