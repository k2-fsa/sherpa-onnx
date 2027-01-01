#!/usr/bin/env bash

set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source ./test-common.sh

if [ ! -d ./english-mfa-v3.1.0 ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/fa-models/english-mfa-v3.1.0.tar.bz2
  tar xvf english-mfa-v3.1.0.tar.bz2
  rm english-mfa-v3.1.0.tar.bz2
fi

out_filename=test_forced_alignment_english.jar
kotlinc-jvm -include-runtime -d $out_filename \
  ForcedAlignmentEnglish.kt \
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

mkdir -p test_forced_alignment_english
mv en.TextGrid test_forced_alignment_english/
cp english-mfa-v3.1.0/en.wav test_forced_alignment_english/
