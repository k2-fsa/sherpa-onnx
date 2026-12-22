#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

if [[ -z "${EXE:-}" ]]; then
  echo "Set EXE to sherpa-onnx-online-speaker-diarization" >&2
  exit 1
fi

MODEL_ARCHIVES=(
  sherpa-onnx-nemotron-3-diarization-fp32-2026-12-21.tar.bz2
  sherpa-onnx-nemotron-3-diarization-int8-2026-12-21.tar.bz2
)
WAVS=(
  0-four-speakers-zh.wav
  1-two-speakers-en.wav
  2-two-speakers-en.wav
  3-two-speakers-en.wav
)
CHUNK_SIZES=(240 480 720 27200)
OUTPUT_FILE="$(mktemp)"
trap 'rm -f "$OUTPUT_FILE" "${WAVS[@]}"' EXIT

for archive in "${MODEL_ARCHIVES[@]}"; do
  download_and_extract \
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/$archive"
done

for precision in fp32 int8; do
  model_dir="sherpa-onnx-nemotron-3-diarization-$precision-2026-12-21"
  if [[ "$precision" == fp32 ]]; then
    model="$model_dir/nemotron-3-diarization.onnx"
  else
    model="$model_dir/nemotron-3-diarization.int8.onnx"
  fi

  for wav in "${WAVS[@]}"; do
    if [[ ! -f "$wav" ]]; then
      download \
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/$wav" \
        "$wav"
    fi

    for chunk_size in "${CHUNK_SIZES[@]}"; do
      echo "Testing $precision model $model with $wav (chunk-size-ms=$chunk_size)"
      if ! "$EXE" --model="$model" --chunk-size-ms="$chunk_size" \
        --num-threads=2 "$wav" >"$OUTPUT_FILE"; then
        cat "$OUTPUT_FILE"
        exit 1
      fi
      if ! tr -d '\r' < "$OUTPUT_FILE" | grep -Eq '^[0-9]+([.][0-9]+)? -- [0-9]+([.][0-9]+)? speaker_0[0-7]$'; then
        cat "$OUTPUT_FILE"
        echo "No valid speaker turns were produced for $precision model, $wav, and chunk-size-ms=$chunk_size" >&2
        exit 1
      fi
      cat "$OUTPUT_FILE"
    done
  done
done
