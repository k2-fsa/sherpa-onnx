#!/usr/bin/env bash

set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source ./test-common.sh

if [ ! -f sherpa-onnx-wenetspeech-yue-u2pp-conformer-ctc-zh-en-cantonese-int8-2025-09-10/model.int8.onnx ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-wenetspeech-yue-u2pp-conformer-ctc-zh-en-cantonese-int8-2025-09-10.tar.bz2
  tar xvf sherpa-onnx-wenetspeech-yue-u2pp-conformer-ctc-zh-en-cantonese-int8-2025-09-10.tar.bz2
  rm sherpa-onnx-wenetspeech-yue-u2pp-conformer-ctc-zh-en-cantonese-int8-2025-09-10.tar.bz2
fi

out_filename=test_offline_wenet_ctc.jar
kotlinc-jvm -include-runtime -d $out_filename \
  test_offline_wenet_ctc.kt \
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
