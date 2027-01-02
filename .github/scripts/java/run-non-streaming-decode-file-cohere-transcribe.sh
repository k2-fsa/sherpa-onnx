#!/usr/bin/env bash
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

set -e

if [ ! -f ./sherpa-onnx-cohere-transcribe-2.0-nano-int8/cohere-encoder.int8.onnx ]; then
  curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2
  tar xvf sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2
  rm sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2
  ls -lh sherpa-onnx-cohere-transcribe-2.0-nano-int8
fi

"$repo_root/.github/scripts/java/run-example.sh" NonStreamingDecodeFileCohereTranscribe
