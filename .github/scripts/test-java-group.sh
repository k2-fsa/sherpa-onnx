#!/usr/bin/env bash

set -euxo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
examples="$repo_root/java-api-examples"
source "$repo_root/.github/scripts/common.sh"
cd "$examples"

run() {
  bash "$repo_root/.github/scripts/java/run-$1.sh"
  cleanup_model_files
}

case "${1:-}" in
  version)
    run version-test
    ;;
  vosk-asr)
    run non-streaming-decode-file-vosk
    run streaming-decode-file-vosk
    ;;
  pocket-tts) run pocket-tts ;;
  offline-machine-translation) run offline-machine-translation ;;
  zipvoice-tts-lexicon) run zipvoice-tts-lexicon ;;
  supertonic-tts) run supertonic-tts ;;
  speaker-identification) run speaker-identification ;;
  tts-kitten-lexicon) run non-streaming-tts-kitten-en-lexicon ;;
  tts-kokoro-lexicon)
    run non-streaming-tts-kokoro-zh-en-lexicon
    run non-streaming-tts-kokoro-en-lexicon
    ;;
  tts-matcha-lexicon)
    run non-streaming-tts-matcha-zh-lexicon
    run non-streaming-tts-matcha-en-lexicon
    ;;
  tts-piper-lexicon)
    run non-streaming-tts-piper-en-lexicon
    run non-streaming-tts-piper-en-with-callback-lexicon
    run non-streaming-tts-piper-vi-lexicon
    ;;
  tts-vits-lexicon) run non-streaming-tts-vits-zh-lexicon ;;
  tts-coqui) run non-streaming-tts-coqui-de ;;
  tts-phonemize-piper)
    run non-streaming-tts-piper-en-phonemize
    run non-streaming-tts-piper-en-with-callback-phonemize
    run non-streaming-tts-vits-de-phonemize
    ;;
  tts-phonemize-other)
    run non-streaming-tts-kitten-en-phonemize
    run non-streaming-tts-kokoro-en-phonemize
    run non-streaming-tts-matcha-en-phonemize
    ;;
  audio-tagging)
    run audio-tagging-zipformer-from-file
    run audio-tagging-ced-from-file
    ;;
  spoken-language-identification) run spoken-language-identification-whisper ;;
  asr-dolphin) run non-streaming-decode-file-dolphin-ctc ;;
  asr-fire-red-ctc) run non-streaming-decode-file-fire-red-asr-ctc ;;
  asr-fire-red-aed) run non-streaming-decode-file-fire-red-asr ;;
  asr-moonshine)
    run non-streaming-decode-file-moonshine-v2
    run non-streaming-decode-file-moonshine
    ;;
  asr-sense-voice)
    run non-streaming-decode-file-sense-voice
    run non-streaming-decode-file-sense-voice-with-hr
    ;;
  asr-whisper)
    run non-streaming-decode-file-whisper
    run non-streaming-decode-file-whisper-multiple
    ;;
  asr-nemo)
    run non-streaming-decode-file-nemo
    run non-streaming-decode-file-nemo-canary
    ;;
  asr-paraformer)
    run non-streaming-decode-file-paraformer
    run inverse-text-normalization-paraformer
    ;;
  asr-zipformer)
    run non-streaming-decode-file-transducer
    run non-streaming-zipformer-ctc-hlg
    run non-streaming-decode-file-transducer-hotwords
    ;;
  asr-ctc)
    run non-streaming-decode-file-zipformer-ctc
    run non-streaming-decode-file-tele-speech-ctc
    ;;
  asr-other)
    run non-streaming-decode-file-medasr-ctc
    run non-streaming-decode-file-omnilingual-asr-ctc
    run non-streaming-decode-file-w2v-bert-ctc
    run non-streaming-decode-file-wenet-ctc
    ;;
  asr-funasr-nano) run non-streaming-decode-file-funasr-nano ;;
  asr-qwen3) run non-streaming-decode-file-qwen3-asr ;;
  asr-streaming)
    run streaming-decode-file-ctc
    run streaming-decode-file-ctc-hlg
    run streaming-decode-file-paraformer
    run streaming-decode-file-transducer
    run streaming-decode-file-tone-ctc
    run inverse-text-normalization-transducer
    ;;
  asr-special) run offline-speaker-diarization ;;
  enhancement)
    run non-streaming-speech-enhancement-voxlock
    run non-streaming-speech-enhancement-voxlock-with-voice-sample
    run streaming-speech-enhancement-voxlock
    run streaming-speech-enhancement-voxlock-with-voice-sample
    run non-streaming-speech-enhancement-gtcrn
    run non-streaming-speech-enhancement-dpdfnet
    run streaming-speech-enhancement-gtcrn
    run streaming-speech-enhancement-dpdfnet
    ;;
  punctuation)
    run online-add-punctuation-zh-en
    run offline-add-punctuation-zh-en
    run offline-add-diacritics
    ;;
  kws-speaker)
    run kws-from-file
    run speaker-identification
    ;;
  vad) run vad ;;
  *)
    echo "Unknown Java test group: ${1:-}" >&2
    exit 2
    ;;
esac
