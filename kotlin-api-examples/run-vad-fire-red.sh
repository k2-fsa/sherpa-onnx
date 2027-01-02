#!/usr/bin/env bash

set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source ./test-common.sh

downloadVadModels

out_filename=test_vad_fire_red.jar
kotlinc-jvm -include-runtime -d $out_filename \
  test_vad_fire_red.kt \
  Vad.kt \
  OnlineStream.kt \
  WaveReader.kt \
  faked-asset-manager.kt

ls -lh $out_filename
java -Djava.library.path=../build/lib -jar $out_filename
