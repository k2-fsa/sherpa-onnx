#!/usr/bin/env bash
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for shard in \
  version vosk forced-alignment-english forced-alignment-chinese \
  vad-models \
  vad-moonshine-silero vad-moonshine-ten vad-moonshine-fire-red \
  vad-whisper-silero vad-whisper-ten vad-whisper-fire-red \
  vad-sensevoice-silero vad-sensevoice-ten vad-sensevoice-fire-red \
  source-separation speech-enhancement-voxlock speech-enhancement-denoisers \
  tts-pocket tts-zipvoice tts-kitten tts-supertonic tts-other \
  asr-cohere asr-qwen3 asr-moonshine-v2 asr-firered-ctc asr-w2v-bert \
  asr-funasr-nano asr-medasr asr-omnilingual asr-wenet asr-t-one \
  asr-canary asr-zipformer-ctc asr-zipformer-ctc-hlg asr-parakeet \
  asr-dolphin asr-firered asr-sensevoice-paraformer-nemo \
  asr-nemotron asr-zipformer-transducer asr-whisper asr-moonshine \
  asr-streaming-zipformer asr-streaming-ctc asr-streaming-paraformer \
  speaker-diarization keyword-spotting audio-tagging speaker-identification \
  spoken-language-identification; do
  echo "===== Node addon API test shard: ${shard} ====="
  "$SCRIPT_DIR/node-addon-tests/${shard}.sh"
done
