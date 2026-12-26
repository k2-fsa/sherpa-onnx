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

echo "----------Forced alignment (english-mfa-v3.1.0)----------"

download_and_extract https://github.com/k2-fsa/sherpa-onnx/releases/download/fa-models/english-mfa-v3.1.0.tar.bz2

node ./test_forced_alignment_english.js
grep -q 'name = "phones"' en.TextGrid
grep -q 'name = "words"' en.TextGrid
cat en.TextGrid

node ./test_forced_alignment_english_async.js
grep -q 'name = "phones"' en-async.TextGrid
grep -q 'name = "words"' en-async.TextGrid
cat en-async.TextGrid

mkdir -p test_forced_alignment_english
mv en.TextGrid en-async.TextGrid test_forced_alignment_english/
cp english-mfa-v3.1.0/en.wav test_forced_alignment_english/
python3 -m pip install soundfile
python3 ../python-api-examples/textgrid-to-word-wavs.py \
  --wav english-mfa-v3.1.0/en.wav \
  --textgrid test_forced_alignment_english/en.TextGrid \
  --out-dir test_forced_alignment_english/word-clips-en
