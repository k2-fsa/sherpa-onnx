#!/usr/bin/env bash
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../common.sh"
d=nodejs-addon-examples
echo "dir: $d"
cd "$SCRIPT_DIR/../../../$d"
arch=$(node -p "require('os').arch()")
platform=$(node -p "require('os').platform()")
node_version=$(node -p "process.versions.node.split('.')[0]")

echo "----------non-streaming asr whisper + vad----------"
download_and_extract https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-tiny.en.tar.bz2

download https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/Obama.wav
# File-based selection must see only the VAD model under test.
rm -f silero_vad.onnx ten-vad.onnx fire_red_vad.onnx
download https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx

node ./test_vad_with_non_streaming_asr_whisper.js
rm -rf sherpa-onnx-whisper-tiny.en
rm -f Obama.wav fire_red_vad.onnx
