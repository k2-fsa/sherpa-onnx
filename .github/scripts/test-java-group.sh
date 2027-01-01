#!/usr/bin/env bash

set -euxo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
examples="$repo_root/java-api-examples"
source "$repo_root/.github/scripts/common.sh"
cd "$examples"

run() {
  bash "./$1"
  cleanup_model_files
}

case "${1:-}" in
  basic)
    run run-version-test.sh
    run run-non-streaming-decode-file-vosk.sh
    run run-streaming-decode-file-vosk.sh
    ;;
  alignment)
    run run-forced-alignment-english.sh
    run run-forced-alignment-chinese.sh
    ;;
  translation)
    run run-offline-machine-translation.sh
    ;;
  enhancement)
    run run-non-streaming-speech-enhancement-voxlock.sh
    run run-non-streaming-speech-enhancement-voxlock-with-voice-sample.sh
    run run-streaming-speech-enhancement-voxlock.sh
    run run-streaming-speech-enhancement-voxlock-with-voice-sample.sh
    run run-non-streaming-speech-enhancement-gtcrn.sh
    run run-non-streaming-speech-enhancement-dpdfnet.sh
    run run-streaming-speech-enhancement-gtcrn.sh
    run run-streaming-speech-enhancement-dpdfnet.sh
    ;;
  tts-lexicon)
    run run-pocket-tts.sh
    run run-zipvoice-tts-lexicon.sh
    run run-supertonic-tts.sh
    run run-non-streaming-tts-kitten-en-lexicon.sh
    run run-non-streaming-tts-kokoro-zh-en-lexicon.sh
    run run-non-streaming-tts-kokoro-en-lexicon.sh
    run run-non-streaming-tts-matcha-zh-lexicon.sh
    run run-non-streaming-tts-matcha-en-lexicon.sh
    run run-non-streaming-tts-piper-en-lexicon.sh
    run run-non-streaming-tts-piper-en-with-callback-lexicon.sh
    run run-non-streaming-tts-piper-vi-lexicon.sh
    run run-non-streaming-tts-coqui-de.sh
    run run-non-streaming-tts-vits-zh-lexicon.sh
    ;;
  tts-phonemize)
    run run-non-streaming-tts-piper-en-phonemize.sh
    run run-non-streaming-tts-piper-en-with-callback-phonemize.sh
    run run-non-streaming-tts-kitten-en-phonemize.sh
    run run-non-streaming-tts-kokoro-en-phonemize.sh
    run run-non-streaming-tts-matcha-en-phonemize.sh
    run run-non-streaming-tts-vits-de-phonemize.sh
    ;;
  asr-offline)
    run run-non-streaming-decode-file-fire-red-asr-ctc.sh
    run run-non-streaming-decode-file-zipformer-ctc.sh
    run run-non-streaming-zipformer-ctc-hlg.sh
    run run-non-streaming-decode-file-dolphin-ctc.sh
    run run-non-streaming-decode-file-moonshine-v2.sh
    run run-non-streaming-decode-file-moonshine.sh
    run run-non-streaming-decode-file-sense-voice.sh
    run run-inverse-text-normalization-paraformer.sh
    run run-non-streaming-decode-file-paraformer.sh
    run run-non-streaming-decode-file-transducer.sh
    run run-non-streaming-decode-file-fire-red-asr.sh
    run run-non-streaming-decode-file-whisper.sh
    run run-non-streaming-decode-file-whisper-multiple.sh
    run run-non-streaming-decode-file-nemo.sh
    ;;
  asr-special)
    run run-offline-speaker-diarization.sh
    if [[ "$RUNNER_OS" != Windows ]]; then
      run run-non-streaming-decode-file-cohere-transcribe.sh
    fi
    if [[ "${JAVA_PLATFORM:-}" != linux-x64 ]]; then
      run run-non-streaming-decode-file-qwen3-asr.sh
    fi
    run run-non-streaming-decode-file-funasr-nano.sh
    run run-non-streaming-decode-file-medasr-ctc.sh
    run run-non-streaming-decode-file-omnilingual-asr-ctc.sh
    run run-non-streaming-decode-file-wenet-ctc.sh
    run run-non-streaming-decode-file-w2v-bert-ctc.sh
    run run-streaming-decode-file-tone-ctc.sh
    run run-non-streaming-decode-file-nemo-canary.sh
    run run-non-streaming-decode-file-sense-voice-with-hr.sh
    ;;
  streaming)
    run run-inverse-text-normalization-transducer.sh
    run run-streaming-decode-file-ctc.sh
    run run-streaming-decode-file-ctc-hlg.sh
    run run-streaming-decode-file-paraformer.sh
    run run-streaming-decode-file-transducer.sh
    ;;
  vad)
    run run-vad-non-streaming-dolphin-ctc.sh
    run run-vad-non-streaming-sense-voice.sh
    run run-vad-non-streaming-paraformer.sh
    run run-ten-vad-remove-silence.sh
    run run-vad-remove-silence.sh
    if [[ "$JAVA_PLATFORM" == linux-x64 ]]; then
      run run-vad-stream.sh
    fi
    ;;
  features)
    run run-online-add-punctuation-zh-en.sh
    run run-offline-add-punctuation-zh-en.sh
    run run-offline-add-diacritics.sh
    run run-kws-from-file.sh
    run run-speaker-identification.sh
    run run-audio-tagging-zipformer-from-file.sh
    run run-audio-tagging-ced-from-file.sh
    run run-spoken-language-identification-whisper.sh
    ;;
  *)
    echo "Unknown Java test group: ${1:-}" >&2
    exit 2
    ;;
esac
