#!/usr/bin/env bash

set -ex
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../common.sh"
download \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/lei-jun-test.wav \
  swift-api-examples/lei-jun-test.wav
cd swift-api-examples
trap 'cleanup_model_files; rm -f lei-jun-test.wav' EXIT
./run-vad-asr-sense-voice.sh ./lei-jun-test.wav
