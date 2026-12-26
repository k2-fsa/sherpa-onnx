#!/usr/bin/env bash

set -ex
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../common.sh"
cd swift-api-examples
download https://huggingface.co/csukuangfj/test-data/resolve/main/Obama.wav \
  ./Obama.wav
trap 'cleanup_model_files; rm -f Obama.wav Obama.srt' EXIT
./run-generate-subtitles-fire-red-vad.sh whisper ./Obama.wav
cat ./Obama.srt
