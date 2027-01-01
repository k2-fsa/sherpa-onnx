#!/usr/bin/env bash

set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source ./test-common.sh

if [ ! -d sherpa-onnx-zipformer-audio-tagging-2024-04-09 ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/audio-tagging-models/sherpa-onnx-zipformer-audio-tagging-2024-04-09.tar.bz2
  tar xvf sherpa-onnx-zipformer-audio-tagging-2024-04-09.tar.bz2
  rm sherpa-onnx-zipformer-audio-tagging-2024-04-09.tar.bz2
fi

out_filename=test_audio_tagging.jar
kotlinc-jvm -include-runtime -d $out_filename \
  test_audio_tagging.kt \
  AudioTagging.kt \
  OfflineStream.kt \
  WaveReader.kt \
  faked-asset-manager.kt \
  faked-log.kt

ls -lh $out_filename

java -Djava.library.path=../build/lib -jar $out_filename
