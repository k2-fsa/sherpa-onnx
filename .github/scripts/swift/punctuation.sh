#!/usr/bin/env bash

set -ex
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../common.sh"
cd swift-api-examples
trap cleanup_model_files EXIT

./run-add-punctuations.sh
rm -f ./add-punctuations
./run-add-punctuations-online.sh
rm -f ./add-punctuation-online

