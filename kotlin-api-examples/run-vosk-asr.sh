#!/usr/bin/env bash

set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source ./test-common.sh

if [ ! -f vosk-model-small-en-us-0.15-onnx-int8/am/final.int8.onnx ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/vosk-model-small-en-us-0.15-onnx-int8.zip
  unzip -o vosk-model-small-en-us-0.15-onnx-int8.zip
  rm vosk-model-small-en-us-0.15-onnx-int8.zip
fi

for mode in offline online; do
  out_filename=test_${mode}_vosk.jar
  if [[ "$mode" == "offline" ]]; then
    recognizer=OfflineRecognizer.kt
    stream=OfflineStream.kt
  else
    recognizer=OnlineRecognizer.kt
    stream=OnlineStream.kt
  fi
  kotlinc-jvm -include-runtime -d "$out_filename" \
    "test_${mode}_vosk.kt" \
    "$recognizer" "$stream" \
    KaldiModelConfig.kt \
    FeatureConfig.kt \
    HomophoneReplacerConfig.kt \
    QnnConfig.kt \
    WaveReader.kt \
    faked-asset-manager.kt \
    faked-log.kt

  java -Djava.library.path=../build/lib -jar "$out_filename"
done
