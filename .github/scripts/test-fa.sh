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

# Ciada is one model for all languages. Test it with the test wavs and the
# lexicons of the MFA packages.
# TODO: use the URL of fa-models once the model is there. See
# .github/workflows/export-ciada.yaml
ciada=ciada-v0.3.1
ciada_url=https://github.com/moglearn/ciada/releases/download/v0.3.1/${ciada}.tar.bz2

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

test_ciada() {
  local language=$1
  local textgrid=ciada-${language}.TextGrid

  log "Test $ciada ($language)"
  if [ ! -d $ciada ]; then
    download_and_extract $ciada_url
    ls -lh $ciada
  fi

  sherpa-onnx-fa \
    --model-type=ciada \
    --model-dir=$ciada \
    --lexicon=${language}-lexicon.txt \
    --wav=${language}.wav \
    --text-file=${language}-text.txt \
    --out=$textgrid

  cat $textgrid
  grep -q 'name = "phones"' $textgrid
  grep -q 'name = "words"' $textgrid
}

fa_language=${1:-all}
if [[ "$fa_language" != all && "$fa_language" != english && "$fa_language" != chinese ]]; then
  echo "Usage: $0 [all|english|chinese]"
  exit 2
fi

if [[ "$fa_language" == all || "$fa_language" == english ]]; then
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
  cp $model/lexicon.txt ./en-lexicon.txt  # used by test_ciada
  rm -rf $model
done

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

test_ciada en
check_word_start ciada-en.TextGrid ask 0.06
check_word_start ciada-en.TextGrid country 0.85
check_word_start ciada-en.TextGrid ask 2.07
check_word_start ciada-en.TextGrid country 3.21

# A recording of 31 s is processed in several parts
repeat_wave en.wav 8 > en-long.wav
for i in 1 2 3 4 5 6 7 8; do cat en-text.txt; echo; done > en-long-text.txt
cp en-lexicon.txt en-long-lexicon.txt
test_ciada en-long
check_word_start ciada-en-long.TextGrid country 0.85
check_word_start ciada-en-long.TextGrid country 16.23
check_word_start ciada-en-long.TextGrid country 30.13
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

  cp $model/zh.wav ./zh.wav  # keep the wav for the artifact upload
  cp $model/lexicon.txt ./zh-lexicon.txt  # used by test_ciada
  rm -rf $model
done

test_ciada zh
check_word_start ciada-zh.TextGrid 不 0.07
check_word_start ciada-zh.TextGrid 国 0.77
check_word_start ciada-zh.TextGrid 而 2.49
check_word_start ciada-zh.TextGrid 国 3.61
fi

rm -rf $ciada en-lexicon.txt en-long-lexicon.txt zh-lexicon.txt en-long.wav

log "generated TextGrid files:"
ls -lh *.TextGrid
