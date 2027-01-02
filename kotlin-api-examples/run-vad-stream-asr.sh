#!/usr/bin/env bash

set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source ./test-common.sh

vad_type="${1:-0}"
asr_type="${2:-whisper}"
case "$vad_type" in
  0|1|2) ;;
  *) echo "Expected VAD type 0, 1, or 2" >&2; exit 1 ;;
esac
case "$asr_type" in
  whisper) wave=./Obama.wav ;;
  sensevoice) wave=./lei-jun-test.wav ;;
  *) echo "Expected whisper or sensevoice" >&2; exit 1 ;;
esac
downloadVadModels

if [[ "$asr_type" == whisper ]] && [ ! -f ./sherpa-onnx-whisper-tiny.en/tiny.en-encoder.int8.onnx ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-tiny.en.tar.bz2
  tar xvf sherpa-onnx-whisper-tiny.en.tar.bz2
  rm sherpa-onnx-whisper-tiny.en.tar.bz2
fi

if [[ "$asr_type" == sensevoice ]] && [ ! -f ./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/tokens.txt ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
  tar xvf sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
  rm sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
fi

out_filename=test_vad_stream_asr.jar
kotlinc-jvm -include-runtime -d $out_filename \
  test_vad_stream_asr.kt \
  Vad.kt \
  OnlineStream.kt \
  OfflineRecognizer.kt \
  OfflineStream.kt \
  FeatureConfig.kt \
  QnnConfig.kt \
  HomophoneReplacerConfig.kt \
  KaldiModelConfig.kt \
  WaveReader.kt \
  faked-asset-manager.kt \
  faked-log.kt

ls -lh $out_filename

java -Djava.library.path=../build/lib -jar "$out_filename" "$vad_type" "$asr_type" "$wave"
