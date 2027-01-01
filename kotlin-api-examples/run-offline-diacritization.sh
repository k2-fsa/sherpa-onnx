#!/usr/bin/env bash

set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source ./test-common.sh

if [[ ! -f ./catt_eo_model_onnx/encoder.onnx || ! -f ./catt_eo_model_onnx/decoder.onnx ]]; then
  curl -SL -O https://github.com/abjadai/catt/releases/download/v2/eo_model_onnx.zip
  rm -rf catt_eo_model_onnx
  unzip -o eo_model_onnx.zip -d catt_eo_model_onnx
  rm eo_model_onnx.zip
fi

out_filename=test_offline_diacritization.jar
kotlinc-jvm -include-runtime -d $out_filename \
  ./test_offline_diacritization.kt \
  ./OfflineDiacritization.kt \
  faked-asset-manager.kt \
  faked-log.kt

ls -lh $out_filename

java -Djava.library.path=../build/lib -jar $out_filename
