#!/usr/bin/env bash

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

log "test online Nemotron speaker diarization (Python API)"

MODEL_ARCHIVE=sherpa-onnx-nemotron-3-diarization-int8-2026-12-21.tar.bz2
MODEL_DIR="${MODEL_ARCHIVE%.tar.bz2}"
WAVE=0-four-speakers-zh.wav

trap 'rm -f "$WAVE"' EXIT
download_and_extract \
  "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/$MODEL_ARCHIVE"
download \
  "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/$WAVE" \
  "$WAVE"

export SHERPA_ONNX_NEMOTRON_MODEL="$PWD/$MODEL_DIR/nemotron-3-diarization.int8.onnx"
python3 ./python-api-examples/online-nemotron-3-speaker-diarization.py \
  --model "$SHERPA_ONNX_NEMOTRON_MODEL" \
  --wav "$PWD/$WAVE"
