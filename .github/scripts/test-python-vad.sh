#!/usr/bin/env bash
# Test file-based VAD examples before the larger model tests.
# Microphone and ALSA examples are excluded.
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

vad_test_dir=$(mktemp -d "./vad-example-test.XXXXXX")
trap 'rm -rf "$vad_test_dir"' EXIT
url=https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models
download "$url/silero_vad.onnx" "$vad_test_dir/silero_vad.onnx"
download "$url/lei-jun-test.wav" "$vad_test_dir/lei-jun-test.wav"

python3 python-api-examples/vad-remove-non-speech-segments-from-file.py \
  --silero-vad-model "$vad_test_dir/silero_vad.onnx" \
  "$vad_test_dir/lei-jun-test.wav" \
  "$vad_test_dir/speech.wav"
