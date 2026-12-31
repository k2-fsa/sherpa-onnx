#!/usr/bin/env bash

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"
log() {
  # This function is from espnet
  local fname=${BASH_SOURCE[1]##*/}
  echo -e "$(date '+%Y-%m-%d %H:%M:%S') (${fname}:${BASH_LINENO[0]}:${FUNCNAME[1]}) $*"
}

log "------------------------------------------------------------"
log "Test sherpa-onnx-fa (forced alignment)                      "
log "------------------------------------------------------------"

# Models: https://github.com/k2-fsa/sherpa-onnx/releases/tag/fa-models
# Each model package ships its own test wav (zh.wav / en.wav) whose
# transcript is documented in the README.md of the package.
# Pass the transcripts via --text-file: non-ASCII values given with --text
# are mangled on Windows, where the CRT converts the command line to the
# ANSI code page before main() sees argv (Chinese becomes '???').
printf '%s' "不要问你的国家能为你做什么，而要问你能为你的国家做什么。" > zh-text.txt
printf '%s' "ask not what your country can do for you, ask what you can do for your country." > en-text.txt

# TODO: use the URL of fa-models once .github/workflows/export-ciada.yaml has
# uploaded the model
ciada=ciada-v0.3.1
ciada_url=https://github.com/moglearn/ciada/releases/download/v0.3.1/${ciada}.tar.bz2

test_ciada() {
  local name=$1
  local lexicon=$2
  local wav=$3
  local text_file=$4

  log "Test $ciada ($name)"
  sherpa-onnx-fa \
    --model-type=ciada \
    --model-dir=$ciada \
    --lexicon=$lexicon \
    --wav=$wav \
    --text-file=$text_file \
    --out=ciada-${name}.TextGrid

  cat ciada-${name}.TextGrid
  grep -q 'name = "phones"' ciada-${name}.TextGrid
}

# Check that a word starts at the given time (in seconds), +/- 50 ms
check_word_start() {
  local textgrid=$1
  local word=$2
  local expected=$3

  awk -v word="\"$word\"" -v expected="$expected" '
    /name = "words"/ { in_words = 1 }
    /xmin = / { start = $3 }
    in_words && /text = / && index($0, word) {
      d = start - expected
      if (d > -0.05 && d < 0.05) found = 1
    }
    END { exit !found }
  ' $textgrid || {
    log "$textgrid: no $word that starts at $expected s"
    exit 1
  }
}

# Repeat a wave file. It must have a header of 44 bytes.
repeat_wave() {
  local in=$1
  local num_repeats=$2
  local num_bytes=$(($(wc -c < $in) - 44))

  print_int32() {
    printf "$(printf '\\x%02x' $(($1 & 255)) $(($1 >> 8 & 255)) $(($1 >> 16 & 255)) $(($1 >> 24 & 255)))"
  }

  head -c 4 $in
  print_int32 $((num_repeats * num_bytes + 36))
  tail -c +9 $in | head -c 32
  print_int32 $((num_repeats * num_bytes))
  for ((i = 0; i != num_repeats; ++i)); do
    tail -c +45 $in
  done
}

fa_language=${1:-all}
if [[ "$fa_language" != all && "$fa_language" != english && "$fa_language" != chinese ]]; then
  echo "Usage: $0 [all|english|chinese]"
  exit 2
fi

download_and_extract $ciada_url
ls -lh $ciada

if [[ "$fa_language" == all || "$fa_language" == english ]]; then
test_ciada en $ciada/lexicon-en.txt $ciada/en.wav en-text.txt
check_word_start ciada-en.TextGrid ask 0.06
check_word_start ciada-en.TextGrid country 0.85
check_word_start ciada-en.TextGrid country 3.21

# A recording of 31 s is processed in several parts
repeat_wave $ciada/en.wav 8 > en-long.wav
for i in 1 2 3 4 5 6 7 8; do
  cat en-text.txt
  echo
done > en-long-text.txt
test_ciada en-long $ciada/lexicon-en.txt en-long.wav en-long-text.txt
check_word_start ciada-en-long.TextGrid country 0.85
check_word_start ciada-en-long.TextGrid country 16.23
check_word_start ciada-en-long.TextGrid country 30.13
rm -f en-long.wav en-long-text.txt

for model in english-mfa-v2.2.1 english-mfa-v3.0.0 english-mfa-v3.1.0; do
  log "Test $model"
  download_and_extract https://github.com/k2-fsa/sherpa-onnx/releases/download/fa-models/${model}.tar.bz2

  ls -lh $model

  sherpa-onnx-fa \
    --model-dir=$model \
    --lexicon=$model/lexicon.txt \
    --wav=$model/en.wav \
    --text-file=en-text.txt \
    --out=${model}.TextGrid

  ls -lh ${model}.TextGrid
  grep -q 'name = "phones"' ${model}.TextGrid
  grep -q 'name = "words"' ${model}.TextGrid

  cp $model/en.wav ./en.wav  # keep the wav for the artifact upload
  rm -rf $model
done
fi

if [[ "$fa_language" == all || "$fa_language" == chinese ]]; then
for model in zh-aishell3-pinyin zh-biaobei-pinyin zh-large-pinyin; do
  log "Test $model"
  download_and_extract https://github.com/k2-fsa/sherpa-onnx/releases/download/fa-models/${model}.tar.bz2

  ls -lh $model

  sherpa-onnx-fa \
    --model-dir=$model \
    --lexicon=$model/lexicon.txt \
    --wav=$model/zh.wav \
    --text-file=zh-text.txt \
    --out=${model}.TextGrid

  ls -lh ${model}.TextGrid
  grep -q 'name = "phones"' ${model}.TextGrid
  grep -q 'name = "words"' ${model}.TextGrid

  if [ $model == zh-aishell3-pinyin ]; then
    test_ciada zh $model/lexicon.txt $model/zh.wav zh-text.txt
    check_word_start ciada-zh.TextGrid 不 0.07
    check_word_start ciada-zh.TextGrid 国 0.77
    check_word_start ciada-zh.TextGrid 而 2.49
  fi

  cp $model/zh.wav ./zh.wav  # keep the wav for the artifact upload
  rm -rf $model
done
fi

rm -rf $ciada

log "generated TextGrid files:"
ls -lh *.TextGrid
