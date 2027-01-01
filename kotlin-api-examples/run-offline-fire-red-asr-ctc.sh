#!/usr/bin/env bash

set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source ./test-common.sh

if [ ! -f ./sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25/tokens.txt ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25.tar.bz2
  tar xvf sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25.tar.bz2
  rm sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25.tar.bz2
fi

out_filename=test_offline_fire_red_asr_ctc.jar
kotlinc-jvm -include-runtime -d $out_filename \
  test_offline_fire_red_asr_ctc.kt \
  FeatureConfig.kt \
  QnnConfig.kt \
  HomophoneReplacerConfig.kt \
  OfflineRecognizer.kt \
  KaldiModelConfig.kt \
  OfflineStream.kt \
  WaveReader.kt \
  faked-asset-manager.kt

ls -lh $out_filename
java -Djava.library.path=../build/lib -jar $out_filename
