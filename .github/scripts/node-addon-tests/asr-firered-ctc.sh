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

echo "----------FireRedAsr CTC----------"
download_and_extract https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25.tar.bz2

node ./test_asr_non_streaming_fire_red_asr_ctc.js
node ./test_asr_non_streaming_fire_red_asr_ctc_async.js

rm -rf sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25
