#!/usr/bin/env bash
set -eo pipefail

source ./setup.sh
base=https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models
files=(silero_vad.onnx ten-vad.onnx Obama.wav lei-jun-test.wav)
sources=(VadStream.java VadStreamAsr.java)
examples=(VadStreamAsr)
detectors=(silero ten)

# FireRed configuration is added in a separate Java binding change.
if [ -f ../sherpa-onnx/java-api/src/main/java/com/k2fsa/sherpa/onnx/FireRedVadModelConfig.java ]; then
  files+=(fire_red_vad.onnx)
  sources+=(VadStreamFireRedAsr.java)
  examples+=(VadStreamFireRedAsr)
  detectors+=(fire-red)
else
  echo "FireRedVadModelConfig is unavailable. Testing Silero and TEN only."
fi
for file in "${files[@]}"; do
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
jars=(../sherpa-onnx/java-api/target/sherpa-onnx-jvm-*.jar)
javac -cp "${jars[0]}" -d "$tmp" "${sources[@]}"

run_example() {
  java -Dsherpa_onnx.native.path="$PWD/../build/lib" -cp "$tmp:${jars[0]}" "$1"
}

run_example VadStream | tee "$tmp/vad.log"
grep -q '^Speech ' "$tmp/vad.log"

for example in "${examples[@]}"; do
  run_example "$example" | tee -a "$tmp/asr.log"
done
for vad in "${detectors[@]}"; do
  for asr in whisper sense-voice; do
    grep -q "^$vad $asr .*: ." "$tmp/asr.log"
  done
done
