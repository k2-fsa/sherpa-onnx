#!/usr/bin/env bash
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

set -e

# please visit
# https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models
# to download more models
if [ ! -f ./vits-piper-vi_VN-vais1000-medium/tokens.txt ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-vi_VN-vais1000-medium.tar.bz2
  tar xf vits-piper-vi_VN-vais1000-medium.tar.bz2
  rm vits-piper-vi_VN-vais1000-medium.tar.bz2
fi

if [ ! -f ./lexicon-vi.txt ]; then
  tmp_lexicon=$(mktemp ./lexicon-vi.txt.XXXXXX)
  trap 'rm -f "$tmp_lexicon"' EXIT
  curl -fSL -o "$tmp_lexicon" https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/lexicon-vi.txt
  mv "$tmp_lexicon" ./lexicon-vi.txt
  trap - EXIT
fi

if [ ! -f ./vietnamese-tn/vietnamese_tn.fst ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vietnamese-tn.tar.bz2
  tar xf vietnamese-tn.tar.bz2
  rm vietnamese-tn.tar.bz2
fi

"$repo_root/.github/scripts/java/run-example.sh" NonStreamingTtsPiperViLexicon
