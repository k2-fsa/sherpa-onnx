#!/usr/bin/env bash

set -ex
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../common.sh"
cd swift-api-examples
trap cleanup_model_files EXIT

./run-forced-alignment-chinese.sh
grep -q 'name = "phones"' zh.TextGrid
grep -q 'name = "words"' zh.TextGrid

mkdir -p test-forced-alignment-chinese
cp zh-aishell3-pinyin/zh.wav test-forced-alignment-chinese/
mv zh.TextGrid test-forced-alignment-chinese/
python3 ../python-api-examples/textgrid-to-word-wavs.py \
  --wav test-forced-alignment-chinese/zh.wav \
  --textgrid test-forced-alignment-chinese/zh.TextGrid \
  --out-dir test-forced-alignment-chinese/word-clips-zh
