#!/usr/bin/env bash
# Test file-based VAD examples before the larger model tests.
# Microphone and ALSA examples are excluded.
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"
repo_root="$PWD"

vad_test_dir=$(mktemp -d "./vad-example-test.XXXXXX")
trap 'rm -rf "$vad_test_dir"' EXIT
url=https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models
download "$url/silero_vad.onnx" "$vad_test_dir/silero_vad.onnx"
download "$url/lei-jun-test.wav" "$vad_test_dir/lei-jun-test.wav"
download "$url/fire_red_vad.onnx" "$vad_test_dir/fire_red_vad.onnx"
download_and_extract \
  "$url/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2" \
  "$vad_test_dir"

python3 python-api-examples/vad-remove-non-speech-segments-from-file.py \
  --silero-vad-model "$vad_test_dir/silero_vad.onnx" \
  "$vad_test_dir/lei-jun-test.wav" \
  "$vad_test_dir/speech.wav"

python_example_dir="$vad_test_dir/fire-red-vad-example"
mkdir -p "$python_example_dir"
cp "$vad_test_dir/fire_red_vad.onnx" "$python_example_dir/"
cp "$vad_test_dir/lei-jun-test.wav" "$python_example_dir/"
cp -r \
  "$vad_test_dir/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17" \
  "$python_example_dir/"
(cd "$python_example_dir" && \
  python3 "$repo_root/python-api-examples/fire-red-vad-with-sense-voice.py")
