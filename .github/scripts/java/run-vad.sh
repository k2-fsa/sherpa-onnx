#!/usr/bin/env bash
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
set -euo pipefail

base=https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models
for file in silero_vad.onnx ten-vad.onnx fire_red_vad.onnx Obama.wav lei-jun-test.wav; do
  if [ ! -s "$file" ]; then
    curl -fSL -O "$base/$file"
  fi
done
for model in sherpa-onnx-whisper-tiny.en sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17; do
  if [ ! -d "$model" ]; then
    curl -fSL -O "$base/$model.tar.bz2"
    tar xjf "$model.tar.bz2"
    rm "$model.tar.bz2"
  fi
done

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

run_example() {
  "$repo_root/.github/scripts/java/run-example.sh" "$@"
}
for detector in silero ten fire-red; do
  run_example VadRemoveSilence "$detector" | tee "$tmp/$detector-vad.log"
  grep -q '^Saved to ' "$tmp/$detector-vad.log"
  for asr in whisper sense-voice; do
    run_example VadAsr "$detector" "$asr" | tee -a "$tmp/asr.log"
    grep -q "^$detector $asr .*: ." "$tmp/asr.log"
  done
done
