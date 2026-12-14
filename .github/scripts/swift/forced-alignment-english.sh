#!/usr/bin/env bash

set -ex
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../common.sh"
cd swift-api-examples
trap cleanup_model_files EXIT

./run-forced-alignment-english.sh
grep -q 'name = "phones"' en.TextGrid
grep -q 'name = "words"' en.TextGrid

mkdir -p test-forced-alignment-english
cp english-mfa-v3.1.0/en.wav test-forced-alignment-english/
mv en.TextGrid test-forced-alignment-english/
python3 ../python-api-examples/textgrid-to-word-wavs.py \
  --wav test-forced-alignment-english/en.wav \
  --textgrid test-forced-alignment-english/en.TextGrid \
  --out-dir test-forced-alignment-english/word-clips-en
