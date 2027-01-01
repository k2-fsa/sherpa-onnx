#!/usr/bin/env bash

set -exo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
source "$SCRIPT_DIR/common.sh"
cd "$REPO_ROOT/swift-api-examples"

case "${1:-}" in
  asr-cohere)
    trap cleanup_model_files EXIT
    ./run-cohere-transcribe.sh
    ;;
  asr-dolphin)
    trap cleanup_model_files EXIT
    ./run-dolphin-ctc-asr.sh
    ;;
  asr-fire-red-ctc)
    trap cleanup_model_files EXIT
    ./run-fire-red-asr-ctc.sh
    ;;
  asr-fire-red)
    trap cleanup_model_files EXIT
    ./run-fire-red-asr.sh
    ;;
  asr-funasr-nano)
    trap cleanup_model_files EXIT
    ./run-funasr-nano-asr.sh
    ;;
  asr-medasr)
    trap cleanup_model_files EXIT
    ./run-medasr-ctc-asr.sh
    ;;
  asr-moonshine)
    trap cleanup_model_files EXIT
    ./run-moonshine-v2-asr.sh
    ;;
  asr-omnilingual)
    trap cleanup_model_files EXIT
    ./run-omnilingual-asr-ctc-asr.sh
    ;;
  asr-qwen3)
    trap cleanup_model_files EXIT
    ./run-qwen3-asr.sh
    ;;
  asr-sense-voice-hr)
    trap cleanup_model_files EXIT
    ./run-decode-file-sense-voice-with-hr.sh
    rm -rf dict lexicon.txt replace.fst test-hr.wav
    ;;
  asr-t-one)
    trap cleanup_model_files EXIT
    ./run-decode-file-t-one-streaming.sh
    ;;
  asr-w2v-bert)
    trap cleanup_model_files EXIT
    ./run-w2v-bert-ctc.sh
    ;;
  asr-wenet)
    trap cleanup_model_files EXIT
    ./run-wenet-ctc-asr.sh
    ;;
  asr-zipformer-ctc)
    trap cleanup_model_files EXIT
    ./run-zipformer-ctc-asr.sh
    ;;
  asr-zipformer-hlg)
    trap cleanup_model_files EXIT
    ./run-zipformer-ctc-hlg.sh
    ;;
  decode-file-non-streaming)
    trap cleanup_model_files EXIT
    ./run-decode-file-non-streaming.sh
    ;;
  decode-file)
    trap cleanup_model_files EXIT
    ./run-decode-file.sh
    rm -f decode-file
    sed -i.bak '/^  modelType = "transducer"$/d' ./decode-file.swift
    ./run-decode-file.sh
    ;;
  forced-alignment-chinese)
    trap cleanup_model_files EXIT
    ./run-forced-alignment-chinese.sh
    grep -q 'name = "phones"' zh.TextGrid
    grep -q 'name = "words"' zh.TextGrid

    mkdir -p test-forced-alignment-chinese
    cp zh-aishell3-pinyin/zh.wav test-forced-alignment-chinese/
    mv zh.TextGrid test-forced-alignment-chinese/
    python3 ../python-api-examples/textgrid-to-word-wavs.py \
      --wav test-forced-alignment-chinese/zh.wav \
      --textgrid test-forced-alignment-chinese/zh.TextGrid \
      --out-dir test-forced-alignment-chinese/word-clips-zh
    ;;
  forced-alignment-english)
    trap cleanup_model_files EXIT
    ./run-forced-alignment-english.sh
    grep -q 'name = "phones"' en.TextGrid
    grep -q 'name = "words"' en.TextGrid

    mkdir -p test-forced-alignment-english
    cp english-mfa-v3.1.0/en.wav test-forced-alignment-english/
    mv en.TextGrid test-forced-alignment-english/
    python3 ../python-api-examples/textgrid-to-word-wavs.py \
      --wav test-forced-alignment-english/en.wav \
      --textgrid test-forced-alignment-english/en.TextGrid \
      --out-dir test-forced-alignment-english/word-clips-en
    ;;
  keyword-spotting)
    trap cleanup_model_files EXIT
    ./run-keyword-spotting-from-file.sh
    rm -f ./keyword-spotting-from-file
    ;;
  machine-translation)
    trap cleanup_model_files EXIT
    # The model package is about 400 MB, so the example runs once and the
    # assertions below check that both requested languages really translated
    # instead of only checking that the example built.
    mt_log=machine-translation.log
    if ! ./run-machine-translation.sh >"$mt_log" 2>&1; then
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
  online-speech-enhancement-voxlock-voice)
    trap cleanup_model_files EXIT
    ./run-online-speech-enhancement-voxlock-with-voice-sample.sh
    ;;
  online-speech-enhancement-voxlock)
    trap cleanup_model_files EXIT
    ./run-online-speech-enhancement-voxlock.sh
    ;;
  speaker-diarization)
    trap cleanup_model_files EXIT
    ./run-speaker-diarization.sh
    rm -f 0-four-speakers-zh.wav
    ;;
  speaker-embeddings)
    trap cleanup_model_files EXIT
    ./run-compute-speaker-embeddings.sh
    rm -f fangjun-sr-1.wav fangjun-sr-2.wav leijun-sr-1.wav
    ;;
  speech-enhancement-voxlock-voice)
    trap cleanup_model_files EXIT
    ./run-speech-enhancement-voxlock-with-voice-sample.sh
    ;;
  speech-enhancement-voxlock)
    trap cleanup_model_files EXIT
    ./run-speech-enhancement-voxlock.sh
    ;;
  spoken-language-identification)
    trap cleanup_model_files EXIT
    ./run-spoken-language-identification.sh
    ;;
  streaming-hlg)
    trap cleanup_model_files EXIT
    ./run-streaming-hlg-decode-file.sh
    rm -f ./streaming-hlg-decode-file
    ;;
  subtitles-fire-red-vad)
    trap cleanup_model_files EXIT
    download https://huggingface.co/csukuangfj/test-data/resolve/main/Obama.wav \
      ./Obama.wav
    trap 'cleanup_model_files; rm -f Obama.wav Obama.srt' EXIT
    ./run-generate-subtitles-fire-red-vad.sh whisper ./Obama.wav
    cat ./Obama.srt
    ;;
  subtitles-ten-vad)
    trap cleanup_model_files EXIT
    download https://huggingface.co/csukuangfj/test-data/resolve/main/Obama.wav \
      ./Obama.wav
    trap 'cleanup_model_files; rm -f Obama.wav Obama.srt' EXIT
    ./run-generate-subtitles-ten-vad.sh whisper ./Obama.wav
    cat ./Obama.srt
    ;;
  subtitles-whisper)
    trap cleanup_model_files EXIT
    download https://huggingface.co/csukuangfj/test-data/resolve/main/Obama.wav \
      ./Obama.wav
    trap 'cleanup_model_files; rm -f Obama.wav Obama.srt' EXIT
    ./run-generate-subtitles.sh whisper ./Obama.wav
    cat ./Obama.srt
    ;;
  tts-kitten)
    trap cleanup_model_files EXIT
    ./run-tts-kitten-en-lexicon.sh
    ;;
  tts-kokoro-en)
    trap cleanup_model_files EXIT
    ./run-tts-kokoro-en-lexicon.sh
    ;;
  tts-kokoro-zh)
    trap cleanup_model_files EXIT
    ./run-tts-kokoro-zh-en-lexicon.sh
    ;;
  tts-matcha-en)
    trap cleanup_model_files EXIT
    ./run-tts-matcha-en-lexicon.sh
    ;;
  tts-matcha-zh)
    trap cleanup_model_files EXIT
    ./run-tts-matcha-zh-lexicon.sh
    ;;
  tts-pocket)
    trap cleanup_model_files EXIT
    ./run-tts-pocket-en.sh
    ;;
  tts-supertonic)
    trap cleanup_model_files EXIT
    ./run-tts-supertonic-en.sh
    ;;
  tts-vits)
    trap cleanup_model_files EXIT
    ./run-tts-vits-lexicon.sh
    ;;
  tts-zipvoice)
    trap cleanup_model_files EXIT
    ./run-tts-zipvoice-lexicon.sh
    rm -f lexicon-en-us.txt
    ;;
  vad-asr-sense-voice)
    trap cleanup_model_files EXIT
    download \
      https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/lei-jun-test.wav \
      ./lei-jun-test.wav
    trap 'cleanup_model_files; rm -f lei-jun-test.wav' EXIT
    ./run-vad-asr-sense-voice.sh ./lei-jun-test.wav
    ;;
  version)
    trap cleanup_model_files EXIT
    ./run-test-version.sh
    ;;
  vosk-offline)
    trap cleanup_model_files EXIT
    ./run-vosk-offline.sh
    ;;
  vosk-online)
    trap cleanup_model_files EXIT
    ./run-vosk-online.sh
    ;;
  offline-punctuation)
    trap cleanup_model_files EXIT
    ./run-add-punctuations.sh
    rm -f ./add-punctuations
    ;;
  online-punctuation)
    trap cleanup_model_files EXIT
    ./run-add-punctuations-online.sh
    rm -f ./add-punctuation-online
    ;;
  speech-enhancement-gtcrn)
    trap cleanup_model_files EXIT
    ./run-speech-enhancement-gtcrn.sh
    ;;
  speech-enhancement-dpdfnet)
    trap cleanup_model_files EXIT
    ./run-speech-enhancement-dpdfnet.sh
    ;;
  online-speech-enhancement-gtcrn)
    trap cleanup_model_files EXIT
    ./run-online-speech-enhancement-gtcrn.sh
    ;;
  online-speech-enhancement-dpdfnet)
    trap cleanup_model_files EXIT
    ./run-online-speech-enhancement-dpdfnet.sh
    ;;
  *)
    echo "Unknown Swift test group: ${1:-<missing>}" >&2
    exit 1
    ;;
esac
