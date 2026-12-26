#!/usr/bin/env bash

set -ex
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../common.sh"
cd swift-api-examples
trap cleanup_model_files EXIT

./run-decode-file.sh
rm -f decode-file
sed -i.bak '/^  modelType = "transducer"$/d' ./decode-file.swift
./run-decode-file.sh
