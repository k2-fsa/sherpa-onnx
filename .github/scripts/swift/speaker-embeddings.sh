#!/usr/bin/env bash

set -ex
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../common.sh"
cd swift-api-examples
trap cleanup_model_files EXIT

./run-compute-speaker-embeddings.sh
rm -f fangjun-sr-1.wav fangjun-sr-2.wav leijun-sr-1.wav

