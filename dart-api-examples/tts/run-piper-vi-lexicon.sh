#!/usr/bin/env bash

set -ex

dart pub get

# Please visit
# https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models
# to download more models

if [[ ! -f ./vits-piper-vi_VN-vais1000-medium/tokens.txt ]]; then
  (
    tmp_dir=$(mktemp -d ./vits-piper-vi.tmp.XXXXXX)
    trap 'rm -rf "$tmp_dir"' EXIT
    curl -fSL -o "$tmp_dir/vits-piper-vi_VN-vais1000-medium.tar.bz2" \
      https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-vi_VN-vais1000-medium.tar.bz2
    tar xf "$tmp_dir/vits-piper-vi_VN-vais1000-medium.tar.bz2" -C "$tmp_dir"
    rm -rf ./vits-piper-vi_VN-vais1000-medium
    mv "$tmp_dir/vits-piper-vi_VN-vais1000-medium" ./vits-piper-vi_VN-vais1000-medium
  )
fi

if [ ! -f ./lexicon-vi.txt ]; then
  (
    tmp_lexicon=$(mktemp ./lexicon-vi.txt.XXXXXX)
    trap 'rm -f "$tmp_lexicon"' EXIT
    curl -fSL -o "$tmp_lexicon" https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/lexicon-vi.txt
    mv "$tmp_lexicon" ./lexicon-vi.txt
  )
fi

if [[ ! -f ./vietnamese-tn/vietnamese_tn.fst ]]; then
  (
    tmp_dir=$(mktemp -d ./vietnamese-tn.tmp.XXXXXX)
    trap 'rm -rf "$tmp_dir"' EXIT
    curl -fSL -o "$tmp_dir/vietnamese-tn.tar.bz2" \
      https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vietnamese-tn.tar.bz2
    tar xf "$tmp_dir/vietnamese-tn.tar.bz2" -C "$tmp_dir"
    rm -rf ./vietnamese-tn
    mv "$tmp_dir/vietnamese-tn" ./vietnamese-tn
  )
fi

dart run \
  ./bin/piper-lexicon.dart \
  --model ./vits-piper-vi_VN-vais1000-medium/vi_VN-vais1000-medium.onnx \
  --tokens ./vits-piper-vi_VN-vais1000-medium/tokens.txt \
  --lexicon ./lexicon-vi.txt \
  --rule-fsts ./vietnamese-tn/vietnamese_tn.fst \
  --sid 0 \
  --speed 1.0 \
  --text 'Xin chào các bạn. Hôm nay là ngày 20/11/2026, cuộc họp bắt đầu lúc 9h30 tại Hà Nội. Giá vé là 150.000đ, giảm 15% so với năm ngoái.' \
  --output-wav piper-vi-lexicon.wav

ls -lh *.wav
