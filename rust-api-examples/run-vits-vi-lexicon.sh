#!/usr/bin/env bash
set -ex

if [ ! -f ./vits-piper-vi_VN-vais1000-medium/vi_VN-vais1000-medium.onnx ] || [ ! -f ./vits-piper-vi_VN-vais1000-medium/tokens.txt ]; then
  (
    tmp=$(mktemp -d ./vits-piper-vi_VN-vais1000-medium.tmp.XXXXXX)
    trap 'rm -rf "$tmp"' EXIT
    curl -fSL -o "$tmp/vits-piper-vi_VN-vais1000-medium.tar.bz2" \
      https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-vi_VN-vais1000-medium.tar.bz2
    tar xf "$tmp/vits-piper-vi_VN-vais1000-medium.tar.bz2" -C "$tmp"
    rm -rf ./vits-piper-vi_VN-vais1000-medium
    mv "$tmp/vits-piper-vi_VN-vais1000-medium" ./vits-piper-vi_VN-vais1000-medium
  )
fi

if [ ! -f ./lexicon-vi.txt ]; then
  (
    tmp=$(mktemp ./lexicon-vi.txt.tmp.XXXXXX)
    trap 'rm -f "$tmp"' EXIT
    curl -fSL -o "$tmp" \
      https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/lexicon-vi.txt
    mv "$tmp" ./lexicon-vi.txt
  )
fi

if [ ! -f ./vietnamese-tn/vietnamese_tn.fst ]; then
  (
    tmp=$(mktemp -d ./vietnamese-tn.tmp.XXXXXX)
    trap 'rm -rf "$tmp"' EXIT
    curl -fSL -o "$tmp/vietnamese-tn.tar.bz2" \
      https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vietnamese-tn.tar.bz2
    tar xf "$tmp/vietnamese-tn.tar.bz2" -C "$tmp"
    rm -rf ./vietnamese-tn
    mv "$tmp/vietnamese-tn" ./vietnamese-tn
  )
fi

cargo run --example vits_tts_lexicon -- \
  --model ./vits-piper-vi_VN-vais1000-medium/vi_VN-vais1000-medium.onnx \
  --tokens ./vits-piper-vi_VN-vais1000-medium/tokens.txt \
  --lexicon ./lexicon-vi.txt \
  --rule-fsts ./vietnamese-tn/vietnamese_tn.fst \
  --debug \
  --output ./generated-vits-vi-lexicon-rust.wav \
  --text "Xin chào Việt Nam! Hôm nay là ngày 20/11/2026, lúc 9h30 sáng. Giá vé là 150.000đ, giảm 15%."
