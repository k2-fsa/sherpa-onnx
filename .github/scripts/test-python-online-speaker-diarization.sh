#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

log "test online Nemotron speaker diarization (Python API)"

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

trap 'rm -f "${WAVS[@]}"' EXIT
for archive in "${MODEL_ARCHIVES[@]}"; do
  download_and_extract \
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/$archive"
done

for wav in "${WAVS[@]}"; do
  download \
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/$wav" \
    "$wav"
done

for precision in fp32 int8; do
  model_dir="sherpa-onnx-nemotron-3-diarization-$precision-2026-12-21"
  if [[ "$precision" == fp32 ]]; then
    model="$model_dir/nemotron-3-diarization.onnx"
  else
    model="$model_dir/nemotron-3-diarization.int8.onnx"
  fi

  for wav in "${WAVS[@]}"; do
    for chunk_size in "${CHUNK_SIZES[@]}"; do
      echo "Testing Python API with $precision model $model, $wav (chunk-size-ms=$chunk_size)"
      python3 ./python-api-examples/online-nemotron-3-speaker-diarization.py \
        --model "$model" \
        --wav "$PWD/$wav" \
        --chunk-size-ms "$chunk_size"
    done
  done
done
