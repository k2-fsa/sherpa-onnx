#!/usr/bin/env bash

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

which "$EXE"
PYTHON=$(command -v python3 || command -v python)

test_model() {
  local repo=sherpa-onnx-tiny-asr-$1
  local model_type=$2
  local suffix=$3
  local decoder_suffix=$4
  local wav=$5
  shift 5  # Remaining arguments are accepted transcripts.

  download_and_extract "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$repo.tar.bz2"

  "$EXE" \
    --tokens="$repo/tokens.txt" \
    --encoder="$repo/encoder.$suffix" \
    --decoder="$repo/decoder.$decoder_suffix" \
    --joiner="$repo/joiner.$suffix" \
    "$repo/test_wavs/$wav" > "$repo/result.json"

  cat "$repo/result.json"
  "$PYTHON" - "$repo/result.json" "$model_type" "$@" <<'PY'
import json
import sys

_, filename, model_type, *expected = sys.argv
with open(filename, encoding="utf-8") as f:
    result = json.load(f)

if result["text"] not in expected:
    sys.exit(f"Expected one of {expected}, got {result['text']!r}")

n = len(result["tokens"])
if not 0 < n == len(result["timestamps"]):
    sys.exit("Expected a timestamp for each TinyASR token")

num_durations = n if model_type == "tdt" else 0
if len(result["durations"]) != num_durations:
    sys.exit(f"Expected {num_durations} token durations for {model_type}")
PY

  rm -rf "$repo"
}

ko="그는 괜찮은 척하려고 애쓰는 것 같았다."
ja="うちの中学は弁当性で、持っていけない場合は50円の学校販売のパンを買う。"
zh_hans="这并不是告别，这是一个篇章的结束，也是新篇章的开始。"
en="However, due to the slow communication channels, styles in the West could lag behind by 25 to 30 years."

# The INT8 Zipformer TDT model uses an FP32 decoder.
test_model zipformer-zh-hans-int8 tdt int8.onnx onnx 0.wav "$zh_hans"
test_model zipformer-en-int8 rnnt int8.onnx int8.onnx 0.wav "$en"

test_model zapformer-ko tdt onnx onnx 0.wav "$ko"
test_model zapformer-ko-int8 tdt int8.onnx int8.onnx 0.wav "$ko"
test_model zapformer-ja tdt onnx onnx ja.wav "$ja"
# The Japanese INT8 model can omit the comma.
test_model zapformer-ja-int8 tdt int8.onnx int8.onnx ja.wav "$ja" "${ja/、/}"
