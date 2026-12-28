#!/usr/bin/env bash
set -ex

if [ ! -f ./fire_red_vad.onnx ]; then
  curl -SL -o fire_red_vad.onnx \
    https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx
fi

if [ ! -f ./lei-jun-test.wav ]; then
  curl -SL -o lei-jun-test.wav \
    https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/lei-jun-test.wav
fi

cargo run --example fire_red_vad_remove_silence -- \
  --input ./lei-jun-test.wav \
  --output ./fire-red-vad-speech.wav \
  --fire-red-vad-model ./fire_red_vad.onnx
