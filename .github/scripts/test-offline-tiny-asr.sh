#!/usr/bin/env bash

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

which "$EXE"
PYTHON=$(command -v python3 || command -v python)

test_model() {
  local repo=sherpa-onnx-tiny-asr-zapformer-$1
  local suffix=$2
  local wav=$3
  shift 3  # Remaining arguments are accepted transcripts.

  download_and_extract "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$repo.tar.bz2"

  "$EXE" \
    --tokens="$repo/tokens.txt" \
    --encoder="$repo/encoder.$suffix" \
    --decoder="$repo/decoder.$suffix" \
    --joiner="$repo/joiner.$suffix" \
    "$repo/test_wavs/$wav" > "$repo/result.json"

  cat "$repo/result.json"
  "$PYTHON" - "$repo/result.json" "$@" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as f:
    result = json.load(f)

if result["text"] not in sys.argv[2:]:
    sys.exit(f"Expected one of {sys.argv[2:]}, got {result['text']!r}")

n = len(result["tokens"])
if not 0 < n == len(result["timestamps"]) == len(result["durations"]):
    sys.exit("Expected a timestamp and duration for each TinyASR token")
PY

  rm -rf "$repo"
}

ko="그는 괜찮은 척하려고 애쓰는 것 같았다."
ja="うちの中学は弁当性で、持っていけない場合は50円の学校販売のパンを買う。"

test_model ko onnx 0.wav "$ko"
test_model ko-int8 int8.onnx 0.wav "$ko"
test_model ja onnx ja.wav "$ja"
# The Japanese INT8 model can omit the comma.
test_model ja-int8 int8.onnx ja.wav "$ja" "${ja/、/}"
