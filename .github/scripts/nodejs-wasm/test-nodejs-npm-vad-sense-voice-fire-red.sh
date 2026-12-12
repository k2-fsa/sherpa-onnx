#!/usr/bin/env bash

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../common.sh"
echo "dir: $d"
cd "$d"
npm install

test_vad_asr() {
  local asr_name="$1"
  local asr_archive="$2"
  local script="$3"
  local audio="$4"
  local vad_model="$5"

  echo "-----test VAD + ${asr_name} (${vad_model})-----"
  download_and_extract "$asr_archive"
  download "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/${audio}"
  download "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/${vad_model}"
  node "./${script}"
  rm -f "$audio" "$vad_model"
  cleanup_model_files
}

test_vad_asr \
  "SenseVoice" \
  "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2" \
  "test-vad-with-non-streaming-asr-sense-voice.js" \
  "lei-jun-test.wav" \
  "fire_red_vad.onnx"
