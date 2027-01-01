#!/usr/bin/env bash

set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source ./test-common.sh

if [ ! -f ./sherpa-onnx-voxnexus-mt-0.6b-int4/encoder.onnx ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/mt-models/sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
  tar xvf sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
  rm sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
fi

out_filename=test_offline_machine_translation.jar
kotlinc-jvm -include-runtime -d "$out_filename" \
  test_offline_machine_translation.kt \
  ../sherpa-onnx/kotlin-api/MachineTranslation.kt \
  faked-asset-manager.kt

ls -lh "$out_filename"
java -Djava.library.path=../build/lib -jar "$out_filename"
