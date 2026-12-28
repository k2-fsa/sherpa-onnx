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

download_and_extract() {
  local url="$1"
  local archive="${url##*/}"
  local directory="${archive%.tar.bz2}"
  local marker="$2"
  if [ ! -f "$marker" ]; then
    (
      local archive_tmp extract_tmp
      archive_tmp=$(mktemp "${archive}.tmp.XXXXXX")
      extract_tmp=$(mktemp -d "${directory}.tmp.XXXXXX")
      trap 'rm -f "$archive_tmp"; rm -rf "$extract_tmp"' EXIT
      curl -fSL -o "$archive_tmp" "$url"
      tar jxf "$archive_tmp" -C "$extract_tmp"
      test -d "$extract_tmp/$directory"
      rm -rf "$directory"
      mv "$extract_tmp/$directory" "$directory"
    )
  fi
}

base_url=https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models
download "$base_url/silero_vad.onnx" ./silero_vad.onnx
download "$base_url/ten-vad.onnx" ./ten-vad.onnx
download "$base_url/fire_red_vad.onnx" ./fire_red_vad.onnx
download "$base_url/Obama.wav" ./Obama.wav
download "$base_url/lei-jun-test.wav" ./lei-jun-test.wav
download_and_extract \
  "$base_url/sherpa-onnx-whisper-tiny.en.tar.bz2" \
  ./sherpa-onnx-whisper-tiny.en/tiny.en-encoder.int8.onnx
download_and_extract \
  "$base_url/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2" \
  ./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/model.int8.onnx

whisper_dir=./sherpa-onnx-whisper-tiny.en
sense_voice_dir=./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17

run_whisper() {
  local vad="$1"
  local model="$2"
  cargo run --example vad_stream_asr -- \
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
  cargo run --example vad_stream_asr -- \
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
