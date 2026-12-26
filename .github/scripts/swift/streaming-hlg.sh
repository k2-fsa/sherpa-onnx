#!/usr/bin/env bash

set -ex
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../common.sh"
cd swift-api-examples
trap cleanup_model_files EXIT

./run-streaming-hlg-decode-file.sh
rm -f ./streaming-hlg-decode-file

