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

echo "----------VAD model and stream API smoke tests----------"
download https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
download https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx
download https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx
node ./test_vad_models.js
rm -f silero_vad.onnx ten-vad.onnx fire_red_vad.onnx
