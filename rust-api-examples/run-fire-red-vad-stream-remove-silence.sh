#!/usr/bin/env bash
set -ex

download() {
  local url="$1"
  local output="$2"
  if [ ! -f "$output" ]; then
    (
      local tmp
      tmp=$(mktemp "${output}.tmp.XXXXXX")
      trap 'rm -f "$tmp"' EXIT
      curl -fSL -o "$tmp" "$url"
      mv "$tmp" "$output"
    )
  fi
}

download \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx \
  ./fire_red_vad.onnx
download \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/lei-jun-test.wav \
  ./lei-jun-test.wav

cargo run --example fire_red_vad_stream_remove_silence -- \
  --input ./lei-jun-test.wav \
  --output ./fire-red-vad-stream-speech.wav \
  --fire-red-vad-model ./fire_red_vad.onnx
