#!/usr/bin/env bash
set -ex

source "$(dirname "$0")/vad-common.sh"

download_and_extract() {
  local directory="$1"
  shift
  local file
  if [ -e "$directory" ]; then
    for file in "$@"; do
      if [ ! -s "$directory/$file" ]; then
        echo "Incomplete model: missing '$directory/$file'. Move '$directory' aside and retry." >&2
        return 1
      fi
    done
    return
  fi
  (
    local tmp
    tmp=$(mktemp -d "${directory}.tmp.XXXXXX")
    trap 'rm -rf "$tmp"' EXIT
    curl -fSL -o "$tmp/model.tar.bz2" "$base_url/$directory.tar.bz2"
    tar jxf "$tmp/model.tar.bz2" -C "$tmp"
    for file in "$@"; do
      test -s "$tmp/$directory/$file"
    done
    mv "$tmp/$directory" "$directory"
  )
}

download "$base_url/silero_vad.onnx" ./silero_vad.onnx
download "$base_url/ten-vad.onnx" ./ten-vad.onnx
download "$base_url/fire_red_vad.onnx" ./fire_red_vad.onnx
download "$base_url/Obama.wav" ./Obama.wav
download "$base_url/lei-jun-test.wav" ./lei-jun-test.wav
whisper_dir=sherpa-onnx-whisper-tiny.en
sense_voice_dir=sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17
download_and_extract "$whisper_dir" \
  tiny.en-encoder.int8.onnx tiny.en-decoder.int8.onnx tiny.en-tokens.txt
download_and_extract "$sense_voice_dir" model.int8.onnx tokens.txt

run_whisper() {
  local vad="$1"
  local model="$2"
  cargo run --example vad_asr -- \
    --input ./Obama.wav \
    --vad "$vad" \
    --vad-model "$model" \
    --asr whisper \
    --encoder "$whisper_dir/tiny.en-encoder.int8.onnx" \
    --decoder "$whisper_dir/tiny.en-decoder.int8.onnx" \
    --tokens "$whisper_dir/tiny.en-tokens.txt"
}

run_sense_voice() {
  local vad="$1"
  local model="$2"
  cargo run --example vad_asr -- \
    --input ./lei-jun-test.wav \
    --vad "$vad" \
    --vad-model "$model" \
    --asr sense-voice \
    --model "$sense_voice_dir/model.int8.onnx" \
    --tokens "$sense_voice_dir/tokens.txt"
}

run_whisper silero ./silero_vad.onnx
run_whisper ten ./ten-vad.onnx
run_whisper fire-red ./fire_red_vad.onnx
run_sense_voice silero ./silero_vad.onnx
run_sense_voice ten ./ten-vad.onnx
run_sense_voice fire-red ./fire_red_vad.onnx
