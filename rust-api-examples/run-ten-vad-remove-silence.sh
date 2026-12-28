#!/usr/bin/env bash
set -ex

source "$(dirname "$0")/vad-common.sh"

download "$base_url/ten-vad.onnx" ./ten-vad.onnx
download "$base_url/lei-jun-test.wav" ./lei-jun-test.wav

cargo run --example ten_vad_remove_silence -- \
    --input ./lei-jun-test.wav \
    --output ./no-silence-ten-vad.wav \
    --ten-vad-model ./ten-vad.onnx
