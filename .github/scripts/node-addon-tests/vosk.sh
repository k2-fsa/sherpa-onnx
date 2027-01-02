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

echo "----------Vosk ONNX ASR (offline and streaming)----------"
download_and_extract https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/vosk-model-small-en-us-0.15-onnx-int8.zip
node ./test_asr_non_streaming_vosk.js
node ./test_asr_non_streaming_vosk_async.js
node ./test_asr_streaming_vosk.js
node ./test_asr_streaming_vosk_async.js
if [ -f ./sherpa-onnx.js ]; then
  node --expose-gc ../scripts/node-addon-api/test/test_asr_streaming_async.js ./sherpa-onnx.js ./vosk-model-small-en-us-0.15-onnx-int8
else
  node --expose-gc ../scripts/node-addon-api/test/test_asr_streaming_async.js sherpa-onnx-node ./vosk-model-small-en-us-0.15-onnx-int8
fi
rm -rf vosk-model-small-en-us-0.15-onnx-int8
