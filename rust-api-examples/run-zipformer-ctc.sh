#!/usr/bin/env bash

set -ex
cd "$(dirname "${BASH_SOURCE[0]}")"

model=sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03
if [[ ! -f "$model/model.int8.onnx" || ! -f "$model/tokens.txt" || ! -f "$model/test_wavs/0.wav" ]]; then
  curl -fSL -O "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$model.tar.bz2"
  tar xvf "$model.tar.bz2"
  rm "$model.tar.bz2"
fi

cargo run --example zipformer_ctc -- \
  --model "$model/model.int8.onnx" \
  --tokens "$model/tokens.txt" \
  --wav "$model/test_wavs/0.wav"
