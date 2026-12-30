#!/usr/bin/env bash
set -eo pipefail

source ./setup.sh
base=https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models
for file in silero_vad.onnx ten-vad.onnx Obama.wav lei-jun-test.wav; do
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
javac -cp "${jars[0]}" -d "$tmp" VadStream.java VadStreamAsr.java

java -Dsherpa_onnx.native.path="$PWD/../build/lib" -cp "$tmp:${jars[0]}" VadStream | tee "$tmp/vad.log"
grep -q '^Speech ' "$tmp/vad.log"

java -Dsherpa_onnx.native.path="$PWD/../build/lib" -cp "$tmp:${jars[0]}" VadStreamAsr | tee "$tmp/asr.log"
for vad in silero ten; do
  for asr in whisper sense-voice; do
    grep -q "^$vad $asr .*: ." "$tmp/asr.log"
  done
done
