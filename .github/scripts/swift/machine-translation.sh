#!/usr/bin/env bash

set -ex
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../common.sh"
cd swift-api-examples
trap cleanup_model_files EXIT

# The model package is about 400 MB, so the example runs once and the
# assertions below check that both requested languages really translated
# instead of only checking that the example built.
mt_log=machine-translation.log
if ! ./run-machine-translation.sh >"$mt_log" 2>&1; then
  cat "$mt_log"
  exit 1
fi
cat "$mt_log"
grep -q '^Complete: true$' "$mt_log"
test "$(grep -c '^Complete: true$' "$mt_log")" -eq 2
grep -Eq '^Translation: .+' "$mt_log"
rm -f "$mt_log"
rm -rf sherpa-onnx-voxnexus-mt-0.6b-int4
