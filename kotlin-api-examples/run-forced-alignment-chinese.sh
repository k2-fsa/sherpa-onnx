#!/usr/bin/env bash

set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source ./test-common.sh

if [ ! -d ./zh-aishell3-pinyin ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/fa-models/zh-aishell3-pinyin.tar.bz2
  tar xvf zh-aishell3-pinyin.tar.bz2
  rm zh-aishell3-pinyin.tar.bz2
fi

out_filename=test_forced_alignment_chinese.jar
kotlinc-jvm -include-runtime -d $out_filename \
  ForcedAlignmentChinese.kt \
  AlignmentInterval.kt \
  AlignmentTier.kt \
  ForcedAligner.kt \
  ForcedAlignerConfig.kt \
  ForcedAlignmentOptions.kt \
  ForcedAlignmentResult.kt \
  OfflineStream.kt \
  WaveReader.kt \
  faked-asset-manager.kt \
  faked-log.kt

ls -lh $out_filename

java -Djava.library.path=../build/lib -Dstdout.encoding=UTF-8 \
  -Dstderr.encoding=UTF-8 -jar $out_filename

mkdir -p test_forced_alignment_chinese
mv zh.TextGrid test_forced_alignment_chinese/
cp zh-aishell3-pinyin/zh.wav test_forced_alignment_chinese/
