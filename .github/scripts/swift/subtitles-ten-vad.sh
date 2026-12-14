#!/usr/bin/env bash

set -ex
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../common.sh"
mkdir -p /Users/fangjun/Desktop
download https://huggingface.co/csukuangfj/test-data/resolve/main/Obama.wav \
  /Users/fangjun/Desktop/Obama.wav
cd swift-api-examples
trap 'cleanup_model_files; rm -f /Users/fangjun/Desktop/Obama.wav' EXIT
./run-generate-subtitles-ten-vad.sh
cat /Users/fangjun/Desktop/Obama.srt
