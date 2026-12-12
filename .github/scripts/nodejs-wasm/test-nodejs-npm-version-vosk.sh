#!/usr/bin/env bash

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../common.sh"
echo "dir: $d"
cd $d
npm install
git status
ls -lh
ls -lh node_modules

echo "---test version---"
node ./test-version.js

echo "---test version---"
node ./test-version.js


echo "---test Vosk ONNX ASR (offline and streaming)---"
download_and_extract https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/vosk-model-small-en-us-0.15-onnx-int8.zip
node ./test-offline-vosk.js
node ./test-online-vosk.js
rm -rf vosk-model-small-en-us-0.15-onnx-int8

