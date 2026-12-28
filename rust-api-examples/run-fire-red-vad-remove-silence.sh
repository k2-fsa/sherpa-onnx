#!/usr/bin/env bash
set -ex

source "$(dirname "$0")/vad-common.sh"

download "$base_url/fire_red_vad.onnx" ./fire_red_vad.onnx
download "$base_url/lei-jun-test.wav" ./lei-jun-test.wav

cargo run --example fire_red_vad_remove_silence -- \
  --input ./lei-jun-test.wav \
  --output ./fire-red-vad-speech.wav \
  --fire-red-vad-model ./fire_red_vad.onnx
