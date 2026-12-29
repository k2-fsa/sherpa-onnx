#!/usr/bin/env bash
set -ex
source "$(dirname "$0")/vad-common.sh"
vad="${1:-silero}"
case "$vad" in
  silero) model=silero_vad.onnx; output=no-silence.wav ;;
  ten) model=ten-vad.onnx; output=no-silence-ten-vad.wav ;;
  fire-red) model=fire_red_vad.onnx; output=fire-red-vad-speech.wav ;;
  *) echo "Unknown VAD '$vad'. Use 'silero', 'ten', or 'fire-red'." >&2; exit 2 ;;
esac
download "$base_url/$model" "./$model"
download "$base_url/lei-jun-test.wav" ./lei-jun-test.wav
cargo run --example vad_remove_silence -- \
  --input ./lei-jun-test.wav --output "./$output" \
  --vad "$vad" --vad-model "./$model"
