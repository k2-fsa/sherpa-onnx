#!/usr/bin/env bash
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../common.sh"
d=nodejs-addon-examples
echo "dir: $d"
cd "$SCRIPT_DIR/../../../$d"

echo "----------offline machine translation----------"

download_and_extract https://github.com/k2-fsa/sherpa-onnx/releases/download/mt-models/sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2

# The example exits with an error unless every translation completes
# with non-empty text.
node ./test_offline_machine_translation.js

rm -rf sherpa-onnx-voxnexus-mt-0.6b-int4
