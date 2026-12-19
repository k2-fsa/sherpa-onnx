#!/usr/bin/env bash
#
# Test group: offline machine translation Python API.
#
# Run .github/scripts/test-python.sh to run every group sequentially.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

log "test VoxNexus-MT Python API"

download_and_extract https://github.com/k2-fsa/sherpa-onnx/releases/download/mt-models/sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2

python3 ./python-api-examples/offline-machine-translation.py

log "test-python-machine-translation.sh passed"
