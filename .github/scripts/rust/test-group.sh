#!/usr/bin/env bash

set -ex
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
source "$REPO_ROOT/.github/scripts/common.sh"
cd "$REPO_ROOT/rust-api-examples"

trap 'bash "$REPO_ROOT/.github/scripts/show-rust-binary-info.sh" --all || true' EXIT

if [[ "${RUST_LINK_MODE:-static}" == "shared" ]]; then
  cargo() {
    if [[ $# -gt 0 && ( "$1" == "run" || "$1" == "test" ) ]]; then
      command cargo "$1" --no-default-features --features shared "${@:2}"
    else
      command cargo "$@"
    fi
  }
  export -f cargo
fi

verify_shared_rpath() {
  local bin="target/debug/examples/version"
  case "$(uname -s)" in
    Linux*)
      if command -v readelf >/dev/null 2>&1; then
        readelf -d "$bin" | grep -Eq '\((RPATH|RUNPATH)\).*\$ORIGIN'
      fi
      (
        tmp_dir="$(mktemp -d)"
        trap 'rm -rf "$tmp_dir"' EXIT
        cp "$bin" target/debug/examples/*.so* "$tmp_dir/"
        if [[ -d /data/data/com.termux ]]; then
          env LD_LIBRARY_PATH=/data/data/com.termux/files/usr/lib "$tmp_dir/version"
        else
          env -u LD_LIBRARY_PATH "$tmp_dir/version"
        fi
      )
      ;;
    Darwin*)
      otool -l "$bin" | grep -A2 LC_RPATH | grep -q '@loader_path'
      (
        tmp_dir="$(mktemp -d)"
        trap 'rm -rf "$tmp_dir"' EXIT
        cp "$bin" target/debug/examples/*.dylib "$tmp_dir/"
        env -u DYLD_LIBRARY_PATH -u DYLD_FALLBACK_LIBRARY_PATH "$tmp_dir/version"
      )
      ;;
  esac
}

case "$1" in
  unit)
    cd ../sherpa-onnx/rust
    if [[ "${RUST_LINK_MODE}" == "shared" ]]; then
      if [[ "${RUST_RUNNER_OS}" == "Windows" ]]; then
        export PATH="$PWD/../../build/install/lib:$PATH"
      fi
      cargo test -p sherpa-onnx
    else
      cargo test -p sherpa-onnx
    fi
    ;;
  basic)
    bash ./run-version.sh
    if [[ "${RUST_LINK_MODE:-static}" == "shared" ]]; then
      verify_shared_rpath
    fi
    bash ./run-zipformer-ctc.sh
    rm -rf sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03
    bash ./run-offline-vosk.sh
    bash ./run-streaming-vosk.sh
    cleanup_model_files
    ;;
  alignment)
    bash ./run-forced-alignment-english.sh
    grep -q 'name = "phones"' en.TextGrid
    grep -q 'name = "words"' en.TextGrid
    bash ./run-forced-alignment-chinese.sh
    grep -q 'name = "phones"' zh.TextGrid
    grep -q 'name = "words"' zh.TextGrid

    mkdir -p test-forced-alignment-english test-forced-alignment-chinese
    cp english-mfa-v3.1.0/en.wav test-forced-alignment-english/
    mv en.TextGrid test-forced-alignment-english/
    cp zh-aishell3-pinyin/zh.wav test-forced-alignment-chinese/
    mv zh.TextGrid test-forced-alignment-chinese/

    if command -v python3 >/dev/null 2>&1; then
      py=python3
    elif command -v python >/dev/null 2>&1; then
      py=python
    else
      py=
    fi

    if [ -n "$py" ]; then
      $py ../python-api-examples/textgrid-to-word-wavs.py \
        --wav test-forced-alignment-english/en.wav \
        --textgrid test-forced-alignment-english/en.TextGrid \
        --out-dir test-forced-alignment-english/word-clips-en
      $py ../python-api-examples/textgrid-to-word-wavs.py \
        --wav test-forced-alignment-chinese/zh.wav \
        --textgrid test-forced-alignment-chinese/zh.TextGrid \
        --out-dir test-forced-alignment-chinese/word-clips-zh
    else
      echo "Python is not available; skipping the word clips"
    fi
    ;;
  enhancement)
    bash ./run-offline-speech-enhancement-voxlock.sh
    bash ./run-offline-speech-enhancement-voxlock-with-voice-sample.sh
    bash ./run-streaming-speech-enhancement-voxlock.sh
    bash ./run-streaming-speech-enhancement-voxlock-with-voice-sample.sh
    bash ./run-offline-speech-enhancement-gtcrn.sh
    bash ./run-offline-speech-enhancement-dpdfnet.sh
    bash ./run-streaming-speech-enhancement-gtcrn.sh
    bash ./run-streaming-speech-enhancement-dpdfnet.sh
    ;;
  tts)
    bash ./run-vits-en-lexicon.sh
    bash ./run-vits-en-phonemize.sh
    rm -rf vits-piper-en_US-amy-low
    rm -f lexicon-en-us.txt
    bash ./run-vits-vi-lexicon.sh
    rm -rf vits-piper-vi_VN-vais1000-medium vietnamese-tn
    rm -f lexicon-vi.txt
    bash ./run-vits-de-phonemize.sh
    rm -rf vits-piper-de_DE-glados-high
    bash ./run-matcha-tts-en-lexicon.sh
    bash ./run-matcha-tts-en-phonemize.sh
    bash ./run-matcha-tts-zh-lexicon.sh
    rm -rf matcha-icefall-en_US-ljspeech matcha-icefall-zh-baker
    rm -f vocos-22khz-univ.onnx lexicon-en-us.txt
    bash ./run-kokoro-tts-en-lexicon.sh
    bash ./run-kokoro-tts-en-phonemize.sh
    rm -rf kokoro-en-v0_19
    rm -f lexicon-en-us.txt
    bash ./run-kokoro-tts-zh-en-lexicon.sh
    rm -rf kokoro-multi-lang-v1_0
    bash ./run-kitten-tts-en-lexicon.sh
    bash ./run-kitten-tts-en-phonemize.sh
    rm -rf kitten-nano-en-v0_1-fp16
    rm -f lexicon-en-us.txt
    bash ./run-pocket-tts.sh
    rm -rf sherpa-onnx-pocket-*
    bash ./run-supertonic-tts.sh
    rm -rf sherpa-onnx-supertonic-*
    bash ./run-zipvoice-tts-lexicon.sh
    rm -rf sherpa-onnx-zipvoice-*
    rm -f vocos_24khz.onnx lexicon-en-us.txt
    ;;
  asr)
    bash ./run-qwen3-asr.sh
    rm -rf sherpa-onnx-qwen3-*
    bash ./run-funasr-nano.sh
    rm -rf sherpa-onnx-funasr-nano-*
    bash ./run-moonshine-v2.sh
    bash ./run-fire-red-asr-ctc.sh
    bash ./run-fire-red-asr.sh
    rm -rf sherpa-onnx-fire-red-asr2-zh_en-int8-2026-02-26
    bash ./run-w2v-bert-ctc.sh
    rm -rf sherpa-onnx-w2v-bert-ctc-gl-int8-2026-11-20
    bash ./run-paraformer.sh
    rm -rf sherpa-onnx-paraformer-zh-small-2024-03-09
    bash ./run-medasr-ctc.sh
    rm -rf sherpa-onnx-medasr-ctc-en-int8-2025-12-25
    bash ./run-telespeech-ctc.sh
    rm -rf sherpa-onnx-telespeech-ctc-int8-zh-2024-06-04
    bash ./run-omnilingual-asr-ctc.sh
    rm -rf sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-int8-2025-11-12
    bash ./run-nemo-parakeet-en.sh
    bash ./run-nemo-canary.sh
    rm -rf sherpa-onnx-nemo-canary-*
    bash ./run-zipformer-vi.sh
    bash ./run-zipformer-zh-en.sh
    bash ./run-zipformer-en.sh
    bash ./run-zipformer-ctc-hlg.sh
    rm -rf sherpa-onnx-zipformer-ctc-en-2023-10-02
    bash ./run-sense-voice.sh
    bash ./run-cohere-transcribe.sh
    rm -rf sherpa-onnx-cohere-transcribe-*
    ;;
  features)
    bash ./run-audio-tagging-zipformer.sh
    rm -rf sherpa-onnx-zipformer-small-audio-tagging-2024-04-15
    bash ./run-audio-tagging-ced.sh
    rm -rf sherpa-onnx-ced-mini-audio-tagging-2024-04-19
    bash ./run-speaker-embedding-extractor.sh
    bash ./run-speaker-embedding-manager.sh
    rm -f 3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx
    rm -rf sr-data
    bash ./run-speaker-embedding-cosine-similarity.sh
    rm -f wespeaker_zh_cnceleb_resnet34.onnx fangjun-sr-1.wav fangjun-sr-2.wav leijun-sr-1.wav
    bash ./run-offline-speaker-diarization.sh
    rm -rf sherpa-onnx-pyannote-segmentation-3-0
    rm -f 3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx 0-four-speakers-zh.wav
    bash ./run-online-punctuation.sh
    rm -rf sherpa-onnx-online-punct-*
    bash ./run-keyword-spotter.sh
    rm -rf sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01-mobile
    bash ./run-spoken-language-identification.sh
    bash ./run-whisper.sh
    rm -rf sherpa-onnx-whisper-tiny spoken-language-identification-test-wavs
    bash ./run-offline-punctuation.sh
    rm -rf sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12-int8
    ;;
  vad-streaming)
    bash ./run-vad-remove-silence.sh silero
    if [[ "$OSTYPE" != msys* && "$OSTYPE" != cygwin* ]]; then
      cargo test --test vad -- --ignored
    fi
    bash ./run-vad-remove-silence.sh ten
    bash ./run-vad-remove-silence.sh fire-red
    bash ./run-vad-asr.sh
    bash ./run-streaming-zipformer-en.sh
    bash ./run-streaming-zipformer-zh-en.sh
    bash ./run-streaming-paraformer.sh
    rm -rf sherpa-onnx-streaming-paraformer-bilingual-zh-en
    bash ./run-streaming-zipformer-ctc-hlg.sh
    rm -rf sherpa-onnx-streaming-zipformer-ctc-small-2024-03-18
    bash ./run-streaming-t-one-ctc.sh
    rm -rf sherpa-onnx-streaming-t-one-russian-2025-09-08
    ;;
  translation)
    mt_log=offline-machine-translation-rust.log
    if ! bash ./run-offline-machine-translation.sh >"$mt_log" 2>&1; then
      cat "$mt_log"
      exit 1
    fi
    cat "$mt_log"
    grep -q '^Complete: true$' "$mt_log"
    test "$(grep -c '^Complete: true$' "$mt_log")" -eq 2
    grep -Eq '^Translation: .+' "$mt_log"
    rm -f "$mt_log"
    rm -rf sherpa-onnx-voxnexus-mt-0.6b-int4
    ;;
  *)
    echo "Unknown Rust test group: ${1:-<missing>}" >&2
    exit 2
    ;;
esac
