#!/usr/bin/env bash

set -ex
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

run_example() {
  local example=$1
  shift

  (
    cd "go-api-examples/$example"
    go mod tidy
    go build
    for run_script in "$@"; do
      bash "./$run_script"
    done
  )
}

run_example_run_sh() {
  (
    cd "go-api-examples/$1"
    go mod tidy
    bash ./run.sh
  )
}

case "${1:-}" in
  basic)
    run_example_run_sh hello-world
    ;;
  alignment)
    bash .github/scripts/go/forced-alignment-english.sh
    bash .github/scripts/go/forced-alignment-chinese.sh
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
  tts)
    run_example supertonic-tts run.sh
    run_example zero-shot-pocket-tts run.sh
    run_example zero-shot-zipvoice-tts run.sh
    run_example non-streaming-tts \
      run-kitten-en.sh \
      run-kokoro-en.sh \
      run-kokoro-zh-en.sh \
      run-matcha-en.sh \
      run-matcha-zh.sh \
      run-vits-ljs.sh \
      run-vits-piper-en_US-lessac-medium.sh \
      run-vits-piper-vi_VN-vais1000-medium.sh \
      run-vits-vctk.sh \
      run-vits-zh-aishell3.sh
    bash .github/scripts/go/non-streaming-tts-phonemize.sh
    ;;
  asr)
    if [[ "$GO_TEST_MODE" == "source" ]]; then
      run_example_run_sh non-streaming-vosk-decode-files
    fi
    run_example non-streaming-decode-files \
      run-dolphin-ctc-base.sh \
      run-fire-red-asr.sh \
      run-moonshine.sh \
      run-nemo-ctc.sh \
      run-paraformer-itn.sh \
      run-paraformer.sh \
      run-sense-voice-small-with-hr.sh \
      run-sense-voice-small.sh \
      run-tdnn-yesno.sh \
      run-telespeech-ctc.sh \
      run-transducer.sh \
      run-wenet-ctc.sh \
      run-whisper.sh \
      run-zipformer-ctc.sh
    run_example non-streaming-cohere-transcribe-decode-files run.sh
    run_example non-streaming-qwen3-asr-decode-files run.sh
    run_example non-streaming-moonshine-v2-decode-files run.sh
    run_example non-streaming-fire-red-asr-ctc-decode-files run.sh
    if [[ "$GO_TEST_MODE" == "source" ]]; then
      run_example non-streaming-w2v-bert-ctc-decode-files run.sh
    fi
    run_example non-streaming-funasr-nano-decode-files run.sh
    run_example non-streaming-medasr-ctc-decode-files run.sh
    run_example non-streaming-omnilingual-asr-ctc-decode-files run.sh
    run_example non-streaming-canary-decode-files run.sh
    run_example offline-zipformer-ctc-hlg run.sh
    ;;
  features)
    if [[ "$GO_TEST_MODE" == "source" ]]; then
      run_example add-diacritics run.sh
    fi
    run_example speaker-identification run.sh
    run_example non-streaming-speaker-diarization run.sh
    if [[ "$GO_TEST_ARCH" != "x86" ]]; then
      run_example source-separation run-spleeter.sh run-uvr.sh
    fi
    run_example audio-tagging run.sh
    run_example keyword-spotting-from-file run.sh
    run_example add-punctuation run.sh
    run_example add-punctuation-online run.sh
    ;;
  vad-streaming)
    if [[ "$GO_TEST_MODE" == "source" ]]; then
      VAD_MODEL=silero bash .github/scripts/go/vad.sh
      VAD_MODEL=ten bash .github/scripts/go/vad.sh
      VAD_MODEL=fire-red bash .github/scripts/go/vad.sh
      run_example_run_sh streaming-vosk-decode-files
    fi
    run_example streaming-decode-files \
      run-paraformer.sh \
      run-t-one-ctc.sh \
      run-transducer-itn.sh \
      run-transducer.sh \
      run-zipformer2-ctc-with-hr.sh \
      run-zipformer2-ctc.sh
    run_example streaming-hlg-decoding run.sh
    ;;
  translation)
    run_example_run_sh offline-machine-translation
    ;;
  *)
    echo "Unknown Go test group: ${1:-<missing>}" >&2
    exit 2
    ;;
esac
