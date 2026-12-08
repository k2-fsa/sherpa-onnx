#!/usr/bin/env bash
#
# Test sherpa-onnx-offline with kaldi nnet3 models exported by scripts/vosk.
#
# sherpa-onnx-offline must be in PATH.
#
# Set SHERPA_ONNX_KALDI_SKIP_LARGE=1 to skip vosk-model-cn-0.22 (a 1.35 GB
# zip whose HCLG graph does not fit into a 32-bit process).

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"
log() {
  # This function is from espnet
  local fname=${BASH_SOURCE[1]##*/}
  echo -e "$(date '+%Y-%m-%d %H:%M:%S') (${fname}:${BASH_LINENO[0]}:${FUNCNAME[1]}) $*"
}

log "------------------------------------------------------------"
log "Test sherpa-onnx-offline with kaldi (vosk ONNX) models       "
log "------------------------------------------------------------"

if ! command -v sherpa-onnx-offline > /dev/null 2>&1; then
  log "sherpa-onnx-offline is not in PATH"
  exit 1
fi

PYTHON=$(command -v python3 || command -v python || true)
if [ -z "$PYTHON" ]; then
  log "python3 (or python) is required to compare the texts"
  exit 1
fi

# Models: the ONNX exports of scripts/vosk, uploaded to the asr-models
# GitHub release.  Each model dir ships test_wavs/ with a wav and
# test_wavs/README.md, whose "Transcript:" section is the expected text.
# The three models cover the code paths:
#   vosk-model-cn-0.22              HCLG graph (big)
#   vosk-model-en-us-0.22-lgraph    HCLr+Gr graph, words.txt present
#   vosk-model-small-en-us-0.15     HCLr+Gr graph, no words.txt

# assert_text <output.json> <test_wavs/README.md>
#   Compares the "text" of the decode result with the transcript in the
#   README.  The transcripts have punctuation and capital letters while
#   the decodes have neither, and the Chinese decode separates words by
#   spaces, so both are compared after NFC + casefold with whitespace
#   and punctuation removed.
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
  local name=$1
  local dir=$name-onnx
  download_and_extract "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$dir.zip"
  ls -lhR "$dir"

  local found=0
  for wav in "$dir"/test_wavs/*.wav; do
    [ -f "$wav" ] || continue
    found=1
    log "Decode $wav with $dir"
    sherpa-onnx-offline \
      --kaldi-model-dir="$dir" \
      --num-run=3 \
      "$wav" > out.json 2> log.txt || { cat log.txt; exit 1; }
    cat log.txt

    cat out.json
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
  run_case vosk-model-cn-0.22
else
  log "Skip vosk-model-cn-0.22 (SHERPA_ONNX_KALDI_SKIP_LARGE=1)"
fi

# lgraph (HCLr + Gr) with words.txt
run_case vosk-model-en-us-0.22-lgraph

# lgraph (HCLr + Gr) without words.txt (FST symbol table only)
run_case vosk-model-small-en-us-0.15

rm -f out.json log.txt

log "------------------------------------------------------------"
log "kaldi (vosk ONNX) models: ALL OK                             "
log "------------------------------------------------------------"
