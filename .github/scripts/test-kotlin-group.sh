#!/usr/bin/env bash

set -euxo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root/kotlin-api-examples"

case "${1:-}" in
  version) bash ./run-version.sh ;;
  vosk-asr) bash ./run-vosk-asr.sh ;;
  pocket-tts) bash ./run-pocket-tts.sh ;;
  offline-machine-translation) bash ./run-offline-machine-translation.sh ;;
  zipvoice-tts-lexicon) bash ./run-zipvoice-tts-lexicon.sh ;;
  supertonic-tts) bash ./run-supertonic-tts.sh ;;
  speaker-embedding-extractor) bash ./run-speaker-embedding-extractor.sh ;;
  online-asr) bash ./run-online-asr.sh ;;
  tts-lexicon) bash ./run-tts-lexicon.sh ;;
  tts-piper-vi-lexicon) bash ./run-tts-piper-vi-lexicon.sh ;;
  tts-phonemize) bash ./run-tts-phonemize.sh ;;
  audio-tagging) bash ./run-audio-tagging.sh ;;
  spoken-language-identification) bash ./run-spoken-language-identification.sh ;;
  asr-dolphin) bash ./run-offline-asr.sh dolphin ;;
  asr-fire-red) bash ./run-offline-asr.sh fire-red ;;
  asr-moonshine) bash ./run-offline-asr.sh moonshine ;;
  asr-sense-voice) bash ./run-offline-asr.sh sense-voice ;;
  asr-whisper) bash ./run-offline-asr.sh whisper ;;
  asr-nemo) bash ./run-offline-asr.sh nemo ;;
  asr-paraformer) bash ./run-offline-asr.sh paraformer ;;
  asr-zipformer) bash ./run-offline-asr.sh zipformer ;;
  asr-zipformer-ctc) bash ./run-offline-asr.sh zipformer-ctc ;;
  inverse-text-normalization-offline-asr) bash ./run-inverse-text-normalization-offline-asr.sh ;;
  inverse-text-normalization-online-asr) bash ./run-inverse-text-normalization-online-asr.sh ;;
  offline-punctuation) bash ./run-offline-punctuation.sh ;;
  offline-diacritization) bash ./run-offline-diacritization.sh ;;
  online-punctuation) bash ./run-online-punctuation.sh ;;
  offline-speaker-diarization) bash ./run-offline-speaker-diarization.sh ;;
  offline-speech-denoiser) bash ./run-offline-speech-denoiser.sh ;;
  online-speech-denoiser) bash ./run-online-speech-denoiser.sh ;;
  offline-sense-voice-with-hr) bash ./run-offline-sense-voice-with-hr.sh ;;
  offline-nemo-canary) bash ./run-offline-nemo-canary.sh ;;
  offline-omnilingual-asr-ctc) bash ./run-offline-omnilingual-asr-ctc.sh ;;
  offline-med-asr-ctc) bash ./run-offline-med-asr-ctc.sh ;;
  offline-moonshine-asr-v2) bash ./run-offline-moonshine-asr-v2.sh ;;
  offline-fire-red-asr-ctc) bash ./run-offline-fire-red-asr-ctc.sh ;;
  offline-funasr-nano) bash ./run-offline-funasr-nano.sh ;;
  offline-qwen3-asr) bash ./run-offline-qwen3-asr.sh ;;
  offline-cohere-transcribe) bash ./run-offline-cohere-transcribe.sh ;;
  offline-w2v-bert-ctc) bash ./run-offline-w2v-bert-ctc.sh ;;
  offline-wenet-ctc) bash ./run-offline-wenet-ctc.sh ;;
  offline-zipformer-ctc-hlg) bash ./run-offline-zipformer-ctc-hlg.sh ;;
  offline-speech-denoiser-voxlock) bash ./run-offline-speech-denoiser-voxlock.sh ;;
  offline-speech-denoiser-voxlock-with-voice-sample) bash ./run-offline-speech-denoiser-voxlock-with-voice-sample.sh ;;
  online-speech-denoiser-voxlock) bash ./run-online-speech-denoiser-voxlock.sh ;;
  online-speech-denoiser-voxlock-with-voice-sample) bash ./run-online-speech-denoiser-voxlock-with-voice-sample.sh ;;
  forced-alignment-english) bash ./run-forced-alignment-english.sh ;;
  forced-alignment-chinese) bash ./run-forced-alignment-chinese.sh ;;
  vad-fire-red) bash ./run-vad-fire-red.sh ;;
  vad-stream-silero) bash ./run-vad-stream.sh 0 ;;
  vad-stream-ten) bash ./run-vad-stream.sh 1 ;;
  vad-stream-fire-red) bash ./run-vad-stream.sh 2 ;;
  vad-silero-whisper) bash ./run-vad-asr.sh 0 whisper ;;
  vad-silero-sensevoice) bash ./run-vad-asr.sh 0 sensevoice ;;
  vad-ten-whisper) bash ./run-vad-asr.sh 1 whisper ;;
  vad-ten-sensevoice) bash ./run-vad-asr.sh 1 sensevoice ;;
  vad-fire-red-whisper) bash ./run-vad-asr.sh 2 whisper ;;
  vad-fire-red-sensevoice) bash ./run-vad-asr.sh 2 sensevoice ;;
  *)
    echo "Unknown Kotlin test group: ${1:-}" >&2
    exit 1
    ;;
esac
