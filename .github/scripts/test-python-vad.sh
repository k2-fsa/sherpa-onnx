#!/usr/bin/env bash
# Test file-based VAD examples before the larger Python model tests.
# Microphone and ALSA replay tests are available for local validation only.
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

vad_test_dir=$(mktemp -d "./vad-example-test.XXXXXX")
trap 'rm -rf "$vad_test_dir"' EXIT
# Python's absolute path works for both native Windows Python and Unix hosts.
export SHERPA_ONNX_VAD_TEST_DATA
SHERPA_ONNX_VAD_TEST_DATA=$(python3 -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$vad_test_dir")

url=https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models
download "$url/silero_vad.onnx" "$vad_test_dir/silero_vad.onnx"
download "$url/lei-jun-test.wav" "$vad_test_dir/lei-jun-test.wav"

python3 sherpa-onnx/python/tests/test_vad_examples.py --verbose \
  TestVadExamples.test_file_example \
  TestVadExamples.test_file_example_48khz \
  TestVadExamples.test_subtitle_pipelines
