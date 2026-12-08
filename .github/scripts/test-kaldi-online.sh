#!/usr/bin/env bash
#
# Test group: streaming kaldi nnet3 (vosk ONNX) models.
#
# Covers feedforward and recurrent models with the streaming CLI.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

log "------------------------------------------------------------"
log "Test sherpa-onnx with kaldi nnet3 models (streaming)        "
log "------------------------------------------------------------"

if ! command -v sherpa-onnx > /dev/null 2>&1; then
  log "sherpa-onnx is not in PATH"
  exit 1
fi

PYTHON=$(command -v python3 || command -v python || true)
if [ -z "$PYTHON" ]; then
  log "python3 (or python) is required to compare the texts"
  exit 1
fi

# HCLG (feedforward and recurrent), lgraph with words.txt, and lgraph
# without words.txt. Each model ships test_wavs/ with a
# wav and test_wavs/README.md, whose "Transcript:" section is the
# expected text.

# assert_text <result.json> <test_wavs/README.md>
#   Compares the "text" of the decode result with the transcript in
#   the README (NFC + casefold, whitespace and punctuation removed).
assert_text() {
  "$PYTHON" - "$1" "$2" <<'PY'
import json
import sys
import unicodedata

# Windows consoles default to a legacy encoding that cannot print the
# Chinese transcripts
sys.stdout.reconfigure(encoding="utf-8")


def normalize(t):
    t = unicodedata.normalize("NFC", t).casefold()
    return "".join(
        ch
        for ch in t
        if not ch.isspace() and not unicodedata.category(ch).startswith("P")
    )


def read_transcript(readme):
    lines = open(readme, encoding="utf-8").read().splitlines()
    try:
        start = lines.index("Transcript:") + 1
    except ValueError:
        sys.exit(f"{readme}: no 'Transcript:' line")
    text = " ".join(line.strip() for line in lines[start:] if line.strip())
    if not text:
        sys.exit(f"{readme}: empty transcript")
    return text


want = read_transcript(sys.argv[2])
print(f"  want: {want}")
results = open(sys.argv[1], encoding="utf-8").read().splitlines()
if len(results) != 3:
    sys.exit(f"Expected 3 decode results, got {len(results)}")
for result in results:
    got = json.loads(result)["text"]
    print(f"  got:  {got}")
    if normalize(got) != normalize(want):
        sys.exit("MISMATCH")
print("TEXT OK")
PY
}

run_case() {
  local dir=$1
  local url=${2:-https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$dir.zip}
  download_and_extract "$url"
  ls -lhR "$dir"

  local found=0
  for wav in "$dir"/test_wavs/*.wav; do
    [ -f "$wav" ] || continue
    found=1
    log "Decode $wav with $dir (streaming)"
    # the streaming CLI prints the result JSON to stderr
    # vosk models decode raw audio: the CLI's default left/right
    # silence padding (for zipformer-style models) inserts words at
    # the utterance edges
    sherpa-onnx \
      --kaldi-model-dir="$dir" \
      --num-threads=1 \
      --num-run=3 \
      --left-padding=0 \
      --right-padding=0 \
      "$wav" > log.txt 2>&1 || { cat log.txt; exit 1; }
    cat log.txt

    grep '^{' log.txt > out.json
    ls -lh out.json
    assert_text out.json "$dir/test_wavs/README.md"
  done

  if [ $found -eq 0 ]; then
    log "$dir/test_wavs has no wav"
    exit 1
  fi

  rm -rf "$dir"
}

if [ "${SHERPA_ONNX_KALDI_SKIP_LARGE:-0}" != "1" ]; then
  # HCLG graph (big model)
  run_case vosk-model-cn-0.22-onnx

  # Recurrent HCLG model. Its archive exceeds GitHub's release asset
  # size limit, so download the int8 export from Hugging Face.
  run_case vosk-model-en-us-0.42-gigaspeech-onnx-int8 \
    https://huggingface.co/csukuangfj/vosk-models-onnx/resolve/main/asr/en/vosk-model-en-us-0.42-gigaspeech-onnx-int8.zip
else
  log "Skip large HCLG models (SHERPA_ONNX_KALDI_SKIP_LARGE=1)"
fi

# lgraph (HCLr + Gr) with words.txt
run_case vosk-model-en-us-0.22-lgraph-onnx

# lgraph (HCLr + Gr) without words.txt (FST symbol table only)
run_case vosk-model-small-en-us-0.15-onnx

rm -f out.json log.txt

log "------------------------------------------------------------"
log "kaldi (vosk ONNX) streaming models: ALL OK                 "
log "------------------------------------------------------------"
