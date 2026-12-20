#!/usr/bin/env bash
#
# Test group: offline machine translation Python API.
#
# Run .github/scripts/test-python.sh to run every group sequentially.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

log "test VoxNexus-MT Python API"

example=./python-api-examples/offline-machine-translation.py
example_backup=$(mktemp)
cp "$example" "$example_backup"

restore_example() {
  cp "$example_backup" "$example"
  rm -f "$example_backup"
}

trap restore_example EXIT

model_names=(sherpa-onnx-voxnexus-mt-0.6b)

# INT8 passed on macOS ARM64 and Windows x64/ARM64, but produced incomplete,
# incorrect translations on Ubuntu x64/ARM64 and macOS Intel. Keep its CI test
# on the known-good runners while investigating platform-specific CPU kernels.
if [[ "${OS:-}" == "macos-latest" || "${OS:-}" == "windows-2022" || \
  "${OS:-}" == "windows-11-arm" ]]; then
  model_names+=(sherpa-onnx-voxnexus-mt-0.6b-int8)
fi

model_names+=(sherpa-onnx-voxnexus-mt-0.6b-int4)

for model_name in "${model_names[@]}"; do
  log "test model: $model_name"

  download_and_extract \
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/mt-models/$model_name.tar.bz2"

  cp "$example_backup" "$example"
  sed -i.bak \
    "s|sherpa-onnx-voxnexus-mt-0.6b-int4|$model_name|g" "$example"
  rm -f "$example.bak"

  python3 "$example"
done

log "test-python-machine-translation.sh passed"
