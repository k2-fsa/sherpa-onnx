#!/usr/bin/env bash

set -ex
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../common.sh"
cd swift-api-examples
trap cleanup_model_files EXIT

./run-speech-enhancement-gtcrn.sh
./run-speech-enhancement-dpdfnet.sh
./run-online-speech-enhancement-gtcrn.sh
./run-online-speech-enhancement-dpdfnet.sh

