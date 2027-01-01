#!/usr/bin/env bash

set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source ./test-common.sh

if [ ! -f ./vits-piper-vi_VN-vais1000-medium/tokens.txt ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-vi_VN-vais1000-medium.tar.bz2
  tar xf vits-piper-vi_VN-vais1000-medium.tar.bz2
  rm vits-piper-vi_VN-vais1000-medium.tar.bz2
fi

if [ ! -f ./lexicon-vi.txt ]; then
  (
    tmp_lexicon=$(mktemp ./lexicon-vi.txt.XXXXXX)
    trap 'rm -f "$tmp_lexicon"' EXIT
    curl -fSL -o "$tmp_lexicon" https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/lexicon-vi.txt
    mv "$tmp_lexicon" ./lexicon-vi.txt
  )
fi

if [ ! -f ./vietnamese-tn/vietnamese_tn.fst ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vietnamese-tn.tar.bz2
  tar xf vietnamese-tn.tar.bz2
  rm vietnamese-tn.tar.bz2
fi

out_filename=test_tts_piper_vi_lexicon.jar
kotlinc-jvm -include-runtime -d $out_filename \
  test_tts_piper_vi_lexicon.kt \
  Tts.kt \
  faked-asset-manager.kt \
  faked-log.kt

ls -lh $out_filename

java -Dfile.encoding=UTF-8 -Dstdout.encoding=UTF-8 -Dstderr.encoding=UTF-8 \
  -Djava.library.path=../build/lib -jar $out_filename
