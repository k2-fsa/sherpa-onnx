#!/usr/bin/env bash

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

echo "EXE is $EXE"
which "$EXE"

repo_url=https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2
download_and_extract "$repo_url"
repo=sherpa-onnx-cohere-transcribe-2.0-nano-int8

shopt -s nullglob
wavs=("$repo"/test_wavs/*.wav)
if [ "${#wavs[@]}" -eq 0 ]; then
  echo "No WAV files found in $repo/test_wavs"
  exit 1
fi

for wav in "${wavs[@]}"; do
  echo "Testing $wav"
  "$EXE" \
    --tokens="$repo/tokens.txt" \
    --cohere-transcribe-encoder="$repo/cohere-encoder.int8.onnx" \
    --cohere-transcribe-decoder="$repo/cohere-decoder.int8.onnx" \
    --cohere-transcribe-language=auto \
    --num-threads=2 \
    "$wav"
done

echo "Testing modified_beam_search"
"$EXE" \
  --tokens="$repo/tokens.txt" \
  --cohere-transcribe-encoder="$repo/cohere-encoder.int8.onnx" \
  --cohere-transcribe-decoder="$repo/cohere-decoder.int8.onnx" \
  --cohere-transcribe-language=auto \
  --decoding-method=modified_beam_search \
  --max-active-paths=4 \
  --num-threads=2 \
  "${wavs[@]}"

echo "Removing downloaded model directory: $repo"
rm -rf "$repo"
