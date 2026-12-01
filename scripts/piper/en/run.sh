#!/usr/bin/env bash
# Copyright    2026  mienaiKnife
#
# Generate English lexicons for Piper/VITS, Kitten, Matcha, and Kokoro v0.19
# models using Misaki word lists and piper_phonemize.
#
# The previous tts-models/lexicon-en-us.txt release is downloaded at runtime
# so that its extra single words and multiword phrase pronunciations can be
# included. We do not commit it to the git repo.

set -ex

cd "$(dirname "$0")"

previous_lexicon=$(mktemp)
trap 'rm -f "$previous_lexicon"' EXIT

wget -q -O "$previous_lexicon" \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/lexicon-en-us.txt

python3 ./generate-lexicon-en.py --lang us \
  --extra-words-from "$previous_lexicon" \
  --preserve-phrases-from "$previous_lexicon"
python3 ./generate-lexicon-en.py --lang gb \
  --extra-words-from "$previous_lexicon"

ls -lh lexicon-en-*.txt
wc -l lexicon-en-*.txt
