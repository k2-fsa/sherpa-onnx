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

echo "----------KittenTTS----------"

download_and_extract https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kitten-nano-en-v0_1-fp16.tar.bz2

# shared English lexicon for the lexicon-based examples
if [ ! -f ./lexicon-en-us.txt ]; then
  download https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/lexicon-en-us.txt
fi

node ./test_tts_non_streaming_kitten_en_lexicon.js
node ./test_tts_non_streaming_kitten_en_lexicon_sync.js
node ./test_tts_non_streaming_kitten_en_phonemize.js
node ./test_tts_non_streaming_kitten_en_phonemize_sync.js

rm -rf kitten-nano-en-v0_1-fp16
