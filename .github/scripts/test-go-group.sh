#!/usr/bin/env bash

set -ex
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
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

run_forced_alignment() {
  local language="$1"
  local example
  local model_dir
  local textgrid
  local wav
  local output_dir
  local clip_dir

  if [[ "$language" == english ]]; then
    example=forced-alignment-english
    model_dir=english-mfa-v3.1.0
    textgrid=en.TextGrid
    wav=en.wav
    output_dir=test-forced-alignment-english
    clip_dir=word-clips-en
  else
    example=forced-alignment-chinese
    model_dir=zh-aishell3-pinyin
    textgrid=zh.TextGrid
    wav=zh.wav
    output_dir=test-forced-alignment-chinese
    clip_dir=word-clips-zh
  fi

  (
    cd "go-api-examples/$example"
    go mod tidy
    go build
    bash ./run.sh
    grep -q 'name = "phones"' "$textgrid"
    grep -q 'name = "words"' "$textgrid"
    cat "$textgrid"
  )

  mkdir -p "$output_dir"
  cp "go-api-examples/$example/$model_dir/$wav" "$output_dir/"
  mv "go-api-examples/$example/$textgrid" "$output_dir/"

  local py=""
  if command -v python3 >/dev/null 2>&1; then
    py=python3
  elif command -v python >/dev/null 2>&1; then
    py=python
  fi

  if [[ -n "$py" ]]; then
    "$py" python-api-examples/textgrid-to-word-wavs.py \
      --wav "$output_dir/$wav" \
      --textgrid "$output_dir/$textgrid" \
      --out-dir "$output_dir/$clip_dir"
  else
    echo "Python is not available; skipping the word clips"
  fi

  rm -rf "go-api-examples/$example/$model_dir"
}

run_non_streaming_tts_phonemize() {
  (
    cd go-api-examples/non-streaming-tts-phonemize
    go mod tidy

    if [[ "$OSTYPE" == msys* || "$OSTYPE" == cygwin* || "$OSTYPE" == win32 ]]; then
      case "$(go env GOARCH)" in
        amd64) triple=x86_64-pc-windows-gnu ;;
        386) triple=i686-pc-windows-gnu ;;
        arm64) triple=aarch64-pc-windows-gnu ;;
      esac
      pp_dir=$(go list -m -f '{{.Dir}}' github.com/csukuangfj/piper-phonemize-go-windows)
      cp -v "$pp_dir/lib/$triple"/*.dll .
    fi

    go build
    ./run-vits-piper-phonemize.sh
    ./run-kitten-en-phonemize.sh
    ./run-kokoro-en-phonemize.sh
    ./run-matcha-en-phonemize.sh
  )
}

run_vad_model() (
  set -euxo pipefail
  local model="$1"
  local vad_file

  case "$model" in
    silero) vad_file=silero_vad.onnx ;;
    ten) vad_file=ten-vad.onnx ;;
    fire-red) vad_file=fire_red_vad.onnx ;;
    *) echo "Unknown VAD model: $model" >&2; return 1 ;;
  esac

  cd go-api-examples
  if [[ ! -f lei-jun-test.wav ]]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/lei-jun-test.wav
  fi

  local example
  for example in vad vad-asr-sense-voice; do
    (
      cd "$example"
      rm -f silero_vad.onnx ten-vad.onnx fire_red_vad.onnx seg-*.wav
      curl -fSL -O "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$vad_file"
      bash ./run.sh ../lei-jun-test.wav | tee vad-output.txt
      if [[ "$example" == vad-asr-sense-voice ]]; then
        grep -Eq '^[0-9]+\.[0-9]+ -- [0-9]+\.[0-9]+: .+' vad-output.txt
      else
        ls -lh seg-*.wav
      fi
    )
  done
)

case "${1:-}" in
  basic)
    run_example_run_sh hello-world
    ;;
  alignment)
    run_forced_alignment english
    run_forced_alignment chinese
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
    run_non_streaming_tts_phonemize
    ;;
  asr)
    run_example_run_sh non-streaming-vosk-decode-files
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
    run_example non-streaming-w2v-bert-ctc-decode-files run.sh
    run_example non-streaming-funasr-nano-decode-files run.sh
    run_example non-streaming-medasr-ctc-decode-files run.sh
    run_example non-streaming-omnilingual-asr-ctc-decode-files run.sh
    run_example non-streaming-canary-decode-files run.sh
    run_example offline-zipformer-ctc-hlg run.sh
    ;;
  features)
    run_example add-diacritics run.sh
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
    run_vad_model silero
    run_vad_model ten
    run_vad_model fire-red
    run_example_run_sh streaming-vosk-decode-files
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
