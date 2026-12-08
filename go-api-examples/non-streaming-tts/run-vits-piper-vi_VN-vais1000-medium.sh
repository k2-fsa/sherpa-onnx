#!/usr/bin/env bash

set -ex

export CGO_ENABLED=1

if [ ! -f ./vits-piper-vi_VN-vais1000-medium/tokens.txt ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-vi_VN-vais1000-medium.tar.bz2
  tar xf vits-piper-vi_VN-vais1000-medium.tar.bz2
  rm vits-piper-vi_VN-vais1000-medium.tar.bz2
fi

if [ ! -f ./lexicon-vi.txt ]; then
  (
    tmp_lexicon=$(mktemp ./lexicon-vi.txt.XXXXXX)
    trap 'rm -f "$tmp_lexicon"' EXIT
    curl -fSL -o "$tmp_lexicon" https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/lexicon-vi.txt
    mv "$tmp_lexicon" ./lexicon-vi.txt
  )
fi

if [ ! -f ./vietnamese-tn/vietnamese_tn.fst ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vietnamese-tn.tar.bz2
  tar xf vietnamese-tn.tar.bz2
  rm vietnamese-tn.tar.bz2
fi

go mod tidy
go build

./non-streaming-tts \
  --vits-model=./vits-piper-vi_VN-vais1000-medium/vi_VN-vais1000-medium.onnx \
  --vits-lexicon=./lexicon-vi.txt \
  --vits-tokens=./vits-piper-vi_VN-vais1000-medium/tokens.txt \
  --tts-rule-fsts=./vietnamese-tn/vietnamese_tn.fst \
  --debug=1 \
  --output-filename=./piper-vi_VN-vais1000-medium.wav \
  'Xin chào các bạn. Hôm nay là ngày 20/11/2026, cuộc họp bắt đầu lúc 9h30 tại Hà Nội. Giá vé là 150.000đ, giảm 15% so với năm ngoái.'
