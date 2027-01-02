#!/usr/bin/env bash
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

set -e

if [[ ! -f "./catt_eo_model_onnx/encoder.onnx" || ! -f "./catt_eo_model_onnx/decoder.onnx"  ]]; then
  curl -SL -O https://github.com/abjadai/catt/releases/download/v2/eo_model_onnx.zip
  unzip eo_model_onnx.zip -d catt_eo_model_onnx
  rm eo_model_onnx.zip
fi

"$repo_root/.github/scripts/java/run-example.sh" OfflineAddDiacritics
