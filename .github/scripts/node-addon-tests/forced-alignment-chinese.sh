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

echo "----------Forced alignment (zh-aishell3-pinyin)----------"

download_and_extract https://github.com/k2-fsa/sherpa-onnx/releases/download/fa-models/zh-aishell3-pinyin.tar.bz2

node ./test_forced_alignment_chinese.js
grep -q 'name = "phones"' zh.TextGrid
grep -q 'name = "words"' zh.TextGrid
cat zh.TextGrid

node ./test_forced_alignment_chinese_async.js
grep -q 'name = "phones"' zh-async.TextGrid
grep -q 'name = "words"' zh-async.TextGrid
cat zh-async.TextGrid

mkdir -p test_forced_alignment_chinese
mv zh.TextGrid zh-async.TextGrid test_forced_alignment_chinese/
cp zh-aishell3-pinyin/zh.wav test_forced_alignment_chinese/
python3 -m pip install soundfile
python3 ../python-api-examples/textgrid-to-word-wavs.py \
  --wav zh-aishell3-pinyin/zh.wav \
  --textgrid test_forced_alignment_chinese/zh.TextGrid \
  --out-dir test_forced_alignment_chinese/word-clips-zh

rm -rf english-mfa-v3.1.0 zh-aishell3-pinyin
