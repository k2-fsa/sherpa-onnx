#!/usr/bin/env bash

set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source ./test-common.sh

vad_type="${1:-0}"
case "$vad_type" in
  0|1|2) ;;
  *) echo "Expected VAD type 0, 1, or 2" >&2; exit 1 ;;
esac
downloadVadModels

out_filename=test_vad.jar
kotlinc-jvm -include-runtime -d "$out_filename" \
  test_vad.kt \
  Vad.kt \
  DenoisedAudio.kt \
  OnlineStream.kt \
  WaveReader.kt \
  faked-asset-manager.kt

ls -lh "$out_filename"
java -Djava.library.path=../build/lib -jar "$out_filename" "$vad_type" ./lei-jun-test.wav
