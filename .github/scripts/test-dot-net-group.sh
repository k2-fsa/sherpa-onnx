#!/usr/bin/env bash

set -ex
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
source "$REPO_ROOT/.github/scripts/common.sh"
EXAMPLES="$REPO_ROOT/dotnet-examples"

run_example() {
  local example="$1"
  shift
  (
    cd "$EXAMPLES/$example"
    for runner in "$@"; do
      bash "./$runner"
      cleanup_model_files
    done
  )
}

run_vad_example() {
  local example="$1"
  run_example "$example" run-silero-vad.sh run-ten-vad.sh run-fire-red-vad.sh
}

case "${1:-}" in
  version)
    run_example version-test run.sh
    ;;
  translation)
    run_example offline-machine-translation run.sh
    ;;
  alignment)
    run_example forced-alignment-english run.sh
    run_example forced-alignment-chinese run.sh
    ;;
  enhancement)
    run_example speech-enhancement-voxlock run.sh
    run_example speech-enhancement-voxlock-with-voice-sample run.sh
    run_example streaming-speech-enhancement-voxlock run.sh
    run_example streaming-speech-enhancement-voxlock-with-voice-sample run.sh
    run_example speech-enhancement-gtcrn run.sh
    run_example speech-enhancement-dpdfnet run.sh
    run_example streaming-speech-enhancement-gtcrn run.sh
    run_example streaming-speech-enhancement-dpdfnet run.sh
    ;;
  tts-kitten-kokoro)
    run_example kitten-tts-lexicon run-kitten-lexicon.sh
    rm -f "$EXAMPLES/kitten-tts-lexicon/lexicon-en-us.txt"
    run_example kitten-tts-phonemize run-kitten-phonemize.sh
    run_example kokoro-tts-lexicon run-kokoro-lexicon.sh
    rm -f "$EXAMPLES/kokoro-tts-lexicon/lexicon-en-us.txt"
    run_example kokoro-tts-phonemize run-kokoro-phonemize.sh
    ;;
  tts-matcha-lexicon)
    run_example offline-tts-lexicon run-matcha-zh-lexicon.sh run-matcha-en-lexicon.sh
    rm -f "$EXAMPLES/offline-tts-lexicon/lexicon-en-us.txt"
    ;;
  tts-vits-lexicon)
    run_example offline-tts-lexicon \
      run-aishell3-lexicon.sh run-piper-lexicon.sh \
      run-piper-vi-lexicon.sh run-hf-fanchen-lexicon.sh
    rm -rf "$EXAMPLES/offline-tts-lexicon/vietnamese-tn"
    rm -f "$EXAMPLES/offline-tts-lexicon/lexicon-en-us.txt" "$EXAMPLES/offline-tts-lexicon/lexicon-vi.txt"
    ;;
  tts-phonemize)
    run_example offline-tts-phonemize run-piper-phonemize.sh run-matcha-en-phonemize.sh
    ;;
  tts-pocket-supertonic)
    run_example pocket-tts-zero-shot run.sh
    run_example supertonic-tts run.sh
    ;;
  tts-zipvoice)
    run_example zipvoice-tts-lexicon run-lexicon.sh
    rm -f "$EXAMPLES/zipvoice-tts-lexicon/lexicon-en-us.txt"
    ;;
  asr-vosk)
    run_example non-streaming-vosk-decode-files run.sh
    run_example streaming-vosk-decode-files run.sh
    ;;
  asr-qwen3)
    run_vad_example vad-non-streaming-qwen3-asr
    run_example non-streaming-qwen3-asr-decode-files run.sh
    ;;
  asr-cohere-moonshine-canary)
    run_example non-streaming-cohere-transcribe-decode-files run.sh
    run_example non-streaming-moonshine-v2-decode-files run.sh
    run_example non-streaming-canary-decode-files run.sh
    ;;
  asr-offline-ctc-a)
    run_example offline-decode-files \
      run-fire-red-asr-ctc.sh run-w2v-bert-ctc.sh run-medasr-ctc.sh \
      run-omnilingual-asr-ctc.sh run-wenet-ctc.sh
    ;;
  asr-offline-ctc-b)
    run_example offline-decode-files \
      run-zipformer-ctc.sh run-dolphin-ctc.sh run-sense-voice-ctc.sh \
      run-paraformer-itn.sh run-telespeech-ctc.sh run-nemo-ctc.sh
    ;;
  asr-fire-red-moonshine-paraformer-zipformer)
    run_example offline-decode-files \
      run-fire-red-asr.sh run-moonshine.sh run-paraformer.sh run-zipformer.sh
    ;;
  asr-hotwords-whisper-tdnn)
    run_example offline-decode-files \
      run-hotwords.sh run-whisper.sh run-tdnn-yesno.sh
    ;;
  asr-funasr-nano)
    run_vad_example vad-non-streaming-funasr-nano
    run_example non-streaming-funasr-nano-decode-files run.sh
    ;;
  asr-paraformer-vad)
    run_vad_example vad-non-streaming-asr-paraformer
    ;;
  asr-vad)
    run_vad_example vad
    ;;
  asr-vad-sense-voice)
    run_vad_example vad-with-sense-voice
    ;;
  features)
    run_example source-separation-spleeter run.sh
    run_example source-separation-uvr run.sh
    run_example offline-audio-tagging run.sh
    ;;
  speaker)
    run_example offline-speaker-diarization run.sh
    rm -f "$EXAMPLES/offline-speaker-diarization"/*.wav
    run_example speaker-identification run.sh
    ;;
  online)
    run_example keyword-spotting-from-files run.sh
    run_example online-decode-files \
      run-t-one-ctc.sh run-transducer-itn.sh run-zipformer2-ctc.sh \
      run-transducer.sh run-paraformer.sh
    run_example offline-punctuation run.sh
    run_example online-punctuation run.sh
    run_example streaming-hlg-decoding run.sh
    run_example offline-zipformer-ctc-hlg run.sh
    run_example spoken-language-identification run.sh
    ;;
  *)
    echo "Usage: $0 {version|translation|alignment|enhancement|tts-kitten-kokoro|tts-matcha-lexicon|tts-vits-lexicon|tts-phonemize|tts-pocket-supertonic|tts-zipvoice|asr-vosk|asr-qwen3|asr-cohere-moonshine-canary|asr-offline-ctc-a|asr-offline-ctc-b|asr-fire-red-moonshine-paraformer-zipformer|asr-hotwords-whisper-tdnn|asr-funasr-nano|asr-paraformer-vad|asr-vad|asr-vad-sense-voice|features|speaker|online}" >&2
    exit 2
    ;;
esac
