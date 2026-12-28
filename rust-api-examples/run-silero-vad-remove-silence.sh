#!/usr/bin/env bash
set -ex

source "$(dirname "$0")/vad-common.sh"

download "$base_url/silero_vad.onnx" ./silero_vad.onnx
download "$base_url/lei-jun-test.wav" ./lei-jun-test.wav

cargo run --example silero_vad_remove_silence -- \
    --input ./lei-jun-test.wav \
    --output ./no-silence.wav \
    --silero-vad-model ./silero_vad.onnx
