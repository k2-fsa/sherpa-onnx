#!/usr/bin/env bash

set -ex
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../.."

# Use the local Dart API for every example, preserving the rest of its pubspec.
# A backup suffix and literal newline work with both BSD and GNU sed.
for pubspec in dart-api-examples/*/pubspec.yaml; do
  sed -i.bak -E 's|^  sherpa_onnx: [^[:space:]].*$|  sherpa_onnx:\
    path: ../../flutter/sherpa_onnx|' "$pubspec"
  rm "$pubspec.bak"
done

# Resolve the platform packages from this checkout as well.
pubspec=flutter/sherpa_onnx/pubspec.yaml
sed -i.bak -E 's|^  (sherpa_onnx_[a-z0-9_]+): [^[:space:]].*$|  \1:\
    path: ../\1|' "$pubspec"
rm "$pubspec.bak"
