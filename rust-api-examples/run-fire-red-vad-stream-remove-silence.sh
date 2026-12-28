#!/usr/bin/env bash
set -ex

if [ ! -f ./fire_red_vad.onnx ]; then
  curl -SLf -O \
    https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx
fi

if [ ! -f ./lei-jun-test.wav ]; then
  curl -SLf -O \
    https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/lei-jun-test.wav
fi

cargo run --example fire_red_vad_stream_remove_silence -- \
  --input ./lei-jun-test.wav \
  --output ./fire-red-vad-stream-speech.wav \
  --fire-red-vad-model ./fire_red_vad.onnx
