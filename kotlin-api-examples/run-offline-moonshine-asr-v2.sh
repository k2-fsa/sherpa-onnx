#!/usr/bin/env bash

set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source ./test-common.sh

if [ ! -f ./sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27/encoder_model.ort ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27.tar.bz2
  tar xvf sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27.tar.bz2
  rm sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27.tar.bz2
fi

out_filename=test_offline_moonshine_asr_v2.jar
kotlinc-jvm -include-runtime -d $out_filename \
  test_offline_moonshine_asr_v2.kt \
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
