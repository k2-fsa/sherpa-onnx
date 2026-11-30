#!/usr/bin/env bash
# Copyright    2026  mienaiKnife
#
# Generate English lexicons for Piper/VITS models and Kokoro v0.19 from the
# Misaki dictionaries.
#
# The previous tts-models/lexicon-en-us.txt release is downloaded at runtime
# so that its multiword phrase pronunciations can be preserved. We do not
# commit it to the git repo.

set -ex

cd "$(dirname "$0")"

previous_lexicon=$(mktemp)
trap 'rm -f "$previous_lexicon"' EXIT

wget -q -O "$previous_lexicon" \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/lexicon-en-us.txt

python3 ./generate-lexicon-en.py --lang us \
  --preserve-phrases-from "$previous_lexicon"
python3 ./generate-lexicon-en.py --lang gb

ls -lh lexicon-en-*.txt
wc -l lexicon-en-*.txt
