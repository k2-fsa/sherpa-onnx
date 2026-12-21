#!/usr/bin/env bash

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

log "test online Nemotron speaker diarization (Python API)"

MODEL_ARCHIVE=sherpa-onnx-nemotron-3-diarization-int8-2026-12-21.tar.bz2
MODEL_DIR="${MODEL_ARCHIVE%.tar.bz2}"
WAVS=(
  0-four-speakers-zh.wav
  1-two-speakers-en.wav
  2-two-speakers-en.wav
  3-two-speakers-en.wav
)
CHUNK_SIZES=(240 480 720 27200)

trap 'rm -f "${WAVS[@]}"' EXIT
download_and_extract \
  "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/$MODEL_ARCHIVE"
for wav in "${WAVS[@]}"; do
  download \
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/$wav" \
    "$wav"
done

export SHERPA_ONNX_NEMOTRON_MODEL="$PWD/$MODEL_DIR/nemotron-3-diarization.int8.onnx"
for wav in "${WAVS[@]}"; do
  for chunk_size in "${CHUNK_SIZES[@]}"; do
    echo "Testing Python API with $wav (chunk-size-ms=$chunk_size)"
    python3 ./python-api-examples/online-nemotron-3-speaker-diarization.py \
      --model "$SHERPA_ONNX_NEMOTRON_MODEL" \
      --wav "$PWD/$wav" \
      --chunk-size-ms "$chunk_size"
  done
done
