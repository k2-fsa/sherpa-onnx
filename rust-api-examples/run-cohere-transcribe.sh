#!/usr/bin/env bash
set -ex

if [ ! -f ./sherpa-onnx-cohere-transcribe-2.0-nano-int8/cohere-encoder.int8.onnx ]; then
  curl -SsL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2

  tar xvf sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2
  rm sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2
  ls -lh sherpa-onnx-cohere-transcribe-2.0-nano-int8
fi

cargo run --example cohere_transcribe -- \
    --wav ./sherpa-onnx-cohere-transcribe-2.0-nano-int8/test_wavs/en_us-1671__row_000110.wav \
    --encoder ./sherpa-onnx-cohere-transcribe-2.0-nano-int8/cohere-encoder.int8.onnx \
    --decoder ./sherpa-onnx-cohere-transcribe-2.0-nano-int8/cohere-decoder.int8.onnx \
    --tokens ./sherpa-onnx-cohere-transcribe-2.0-nano-int8/tokens.txt \
    --language en \
    --transcript-mode verbatim \
    --num-threads 2 \
    --debug
