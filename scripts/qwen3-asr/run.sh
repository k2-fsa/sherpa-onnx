#!/usr/bin/env bash
set -ex

REPO_ID="${REPO_ID:-Reson8/Rumble-2-Flash}"
MODEL_DIR="${MODEL_DIR:-./rumble-2-flash-hf}"
OUT_DIR="${OUT_DIR:-./rumble-2-flash-onnx}"

pip install -q torch --index-url https://download.pytorch.org/whl/cpu
pip install -q onnx onnxruntime safetensors huggingface_hub sherpa-onnx soundfile

python3 -c '
import sys
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id=sys.argv[1],
    local_dir=sys.argv[2],
    ignore_patterns=["ctc/*", "*.pt", "*.bin"],
)
' "${REPO_ID}" "${MODEL_DIR}"

python3 ./export_onnx.py \
  --model-dir "${MODEL_DIR}" \
  --out-dir "${OUT_DIR}" \
  --max-total-len 512 \
  --verify

ls -lh "${OUT_DIR}" "${OUT_DIR}/tokenizer"
