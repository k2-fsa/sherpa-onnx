#!/usr/bin/env bash

set -ex
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../common.sh"
cd "$SCRIPT_DIR/../../../dart-api-examples"

groups=(
  basic
  machine-translation
  alignment
  enhancement-voxlock
  tts-pocket-kitten-supertonic
  tts-kokoro
  tts-matcha-zipvoice
  tts-vits
  asr-ctc
  asr-large
  asr-multilingual
  asr-transducer
  enhancement
  streaming-asr
  features
  vad-basic
  vad-ctc
  vad-transducer
  vad-sensevoice
)

group="${1:-all}"
if [[ "$group" == "--list" ]]; then
  printf '%s\n' "${groups[@]}"
  exit 0
fi
if [[ "$group" == "all" ]]; then
  for group in "${groups[@]}"; do
    bash "$SCRIPT_DIR/test-group.sh" "$group"
  done
  exit 0
fi

case "$group" in
  basic)
    echo '----------Version----------'
    pushd version
    ./run.sh
    popd
    echo '----------Vosk non-streaming ASR----------'
    pushd non-streaming-asr
    ./run-vosk.sh
    cleanup_model_files
    popd

    echo '----------Vosk streaming ASR----------'
    pushd streaming-asr
    ./run-vosk.sh
    cleanup_model_files
    popd
    ;;
  machine-translation)
    echo '----------Machine translation----------'
    pushd machine-translation
    if ! ./run.sh > machine-translation.log 2>&1; then
      cat machine-translation.log
      exit 1
    fi
    cat machine-translation.log
    # The example translates into two languages.
    [ "$(grep -c '^Complete: true' machine-translation.log)" -eq 2 ]
    [ "$(grep -c '^Translation: .' machine-translation.log)" -eq 2 ]
    rm -rf machine-translation.log sherpa-onnx-voxnexus-mt-0.6b-int4
    popd
    ;;
  alignment)
    echo '----------Forced alignment (English)----------'
    pushd forced-alignment-english
    ./run.sh
    popd
    grep -q 'name = "phones"' forced-alignment-english/en.TextGrid
    grep -q 'name = "words"' forced-alignment-english/en.TextGrid
    cat forced-alignment-english/en.TextGrid

    echo '----------Forced alignment (Chinese)----------'
    pushd forced-alignment-chinese
    ./run.sh
    popd
    grep -q 'name = "phones"' forced-alignment-chinese/zh.TextGrid
    grep -q 'name = "words"' forced-alignment-chinese/zh.TextGrid
    cat forced-alignment-chinese/zh.TextGrid

    mkdir -p test-forced-alignment-english test-forced-alignment-chinese
    cp forced-alignment-english/english-mfa-v3.1.0/en.wav test-forced-alignment-english/
    mv forced-alignment-english/en.TextGrid test-forced-alignment-english/
    cp forced-alignment-chinese/zh-aishell3-pinyin/zh.wav test-forced-alignment-chinese/
    mv forced-alignment-chinese/zh.TextGrid test-forced-alignment-chinese/

    # The word clips need Python; skip them where it is missing (e.g. Termux).
    # The helper itself skips when soundfile is not installed. Termux calls the
    # interpreter `python`, most other platforms `python3`.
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

    rm -rf forced-alignment-english/english-mfa-v3.1.0 forced-alignment-chinese/zh-aishell3-pinyin
    ;;
  enhancement-voxlock)
    pushd speech-enhancement-voxlock
    echo "speech enhancement with VoxLock"
    ./run.sh
    popd

    pushd speech-enhancement-voxlock-with-voice-sample
    echo "speech enhancement with VoxLock and a voice sample"
    ./run.sh
    popd

    pushd streaming-speech-enhancement-voxlock
    echo "streaming speech enhancement with VoxLock"
    ./run.sh
    popd

    pushd streaming-speech-enhancement-voxlock-with-voice-sample
    echo "streaming speech enhancement with VoxLock and a voice sample"
    ./run.sh
    popd
    ;;
  tts-pocket-kitten-supertonic)
    pushd tts
    ./run-pocket-en.sh
    ./run-kitten-en-lexicon.sh
    ./run-kitten-en-phonemize.sh
    ./run-supertonic-en.sh
    cleanup_model_files
    popd
    ;;
  tts-kokoro)
    pushd tts
    ./run-kokoro-zh-en-lexicon.sh
    ./run-kokoro-en-lexicon.sh
    ./run-kokoro-en-phonemize.sh
    cleanup_model_files
    popd
    ;;
  tts-matcha-zipvoice)
    pushd tts
    ./run-matcha-zh-lexicon.sh
    ./run-matcha-en-lexicon.sh
    ./run-matcha-en-phonemize.sh
    ./run-zipvoice-zh-en-lexicon.sh
    ls -lh *.wav
    rm -rf matcha-icefall-*
    rm -rf sherpa-onnx-zipvoice-*
    rm -f lexicon-en-us.txt
    rm *.onnx
    popd
    ;;
  tts-vits)
    pushd tts
    echo '----------piper tts----------'
    ./run-piper-lexicon.sh
    ./run-piper-vi-lexicon.sh
    ./run-piper-phonemize.sh
    rm -f lexicon-en-us.txt lexicon-vi.txt
    rm -rf vits-piper-* vietnamese-tn

    echo '----------german tts----------'
    ./run-vits-de-phonemize.sh
    rm -rf vits-piper-*

    echo '----------coqui tts----------'
    ./run-coqui.sh
    rm -rf vits-coqui-*

    echo '----------zh tts----------'
    ./run-vits-zh-lexicon.sh
    rm -rf sherpa-onnx-*

    ls -lh *.wav

    popd # tts
    ;;
  asr-ctc)
    pushd non-streaming-asr
    echo '----------Moonshine v2----------'
    ./run-moonshine-v2.sh
    rm -rf sherpa-onnx-*

    echo '----------Wenet CTC----------'
    ./run-wenet-ctc.sh
    rm -rf sherpa-onnx-*

    echo '----------Zipformer CTC----------'
    ./run-zipformer-ctc.sh
    rm -rf sherpa-onnx-*

    echo '----------Zipformer CTC HLG----------'
    ./run-zipformer-ctc-hlg.sh
    rm -rf sherpa-onnx-*
    popd
    ;;
  asr-large)
    pushd non-streaming-asr
    echo '----------Cohere Transcribe----------'
    ./run-cohere-transcribe.sh
    rm -rf sherpa-onnx-*

    echo '----------Qwen3 ASR----------'
    ./run-qwen3-asr.sh
    rm -rf sherpa-onnx-*

    echo '----------FireRedASR CTC----------'
    ./run-fire-red-asr-ctc.sh
    rm -rf sherpa-onnx-*

    echo '----------w2v-BERT CTC----------'
    ./run-w2v-bert-ctc.sh
    rm -rf sherpa-onnx-*

    echo '----------FunASR Nano----------'
    ./run-funasr-nano.sh
    rm -rf sherpa-onnx-*

    echo '----------MedASR CTC----------'
    ./run-medasr-ctc.sh
    rm -rf sherpa-onnx-*

    echo '----------Omnilingual ASR CTC----------'
    ./run-omnilingual-asr-ctc.sh
    rm -rf sherpa-onnx-*
    popd
    ;;
  asr-multilingual)
    pushd non-streaming-asr
    echo '----------SenseVoice----------'
    ./run-sense-voice-with-hr.sh
    ./run-sense-voice.sh
    rm -rf sherpa-onnx-*

    echo '----------FireRedAsr----------'
    ./run-fire-red-asr.sh
    rm -rf sherpa-onnx-fire-red-asr-*

    echo '----------NeMo transducer----------'
    ./run-nemo-transducer.sh
    rm -rf sherpa-onnx-*

    echo '----------Dolphin CTC----------'
    ./run-dolphin-ctc.sh
    rm -rf sherpa-onnx-*

    echo '----------NeMo CTC----------'
    ./run-nemo-ctc.sh
    rm -rf sherpa-onnx-*

    echo '----------TeleSpeech CTC----------'
    ./run-telespeech-ctc.sh
    rm -rf sherpa-onnx-*
    popd
    ;;
  asr-transducer)
    pushd non-streaming-asr
    echo '----------moonshine----------'
    ./run-moonshine.sh
    ./run-moonshine-async.sh
    rm -rf sherpa-onnx-*

    echo '----------whisper----------'
    ./run-whisper.sh
    rm -rf sherpa-onnx-*

    echo '----------zipformer transducer----------'
    ./run-zipformer-transducer.sh
    rm -rf sherpa-onnx-*

    echo '----------paraformer itn----------'
    ./run-paraformer-itn.sh

    echo '----------paraformer----------'
    ./run-paraformer.sh
    rm -rf sherpa-onnx-*
    popd
    ;;
  enhancement)
    pushd speech-enhancement-gtcrn
    echo "speech enhancement with gtcrn models"
    ./run.sh
    ls -lh
    popd

    pushd speech-enhancement-dpdfnet
    echo "speech enhancement with dpdfnet models"
    ./run.sh
    ls -lh
    popd

    pushd streaming-speech-enhancement-gtcrn
    echo "streaming speech enhancement with gtcrn models"
    ./run.sh
    ls -lh
    popd

    pushd streaming-speech-enhancement-dpdfnet
    echo "streaming speech enhancement with dpdfnet models"
    ./run.sh
    ls -lh
    popd
    ;;
  streaming-asr)
    pushd streaming-asr

    echo '----------streaming T-one ctc----------'
    ./run-t-one-ctc.sh
    rm -rf sherpa-onnx-*

    echo '----------streaming zipformer ctc HLG----------'
    ./run-zipformer-ctc-hlg.sh
    rm -rf sherpa-onnx-*

    echo '----------streaming zipformer ctc----------'
    ./run-zipformer-ctc.sh
    rm -rf sherpa-onnx-*

    echo '----------streaming zipformer transducer----------'
    ./run-zipformer-transducer-itn.sh
    ./run-zipformer-transducer.sh
    rm -f itn*
    rm -rf sherpa-onnx-*

    echo '----------streaming NeMo transducer----------'
    ./run-nemo-transducer.sh
    rm -rf sherpa-onnx-*

    echo '----------streaming paraformer----------'
    ./run-paraformer.sh
    rm -rf sherpa-onnx-*

    popd # streaming-asr
    ;;
  features)
    pushd spoken-language-identification
    ./run-whisper.sh
    popd
    pushd speaker-diarization
    echo '----------speaker diarization----------'
    ./run.sh
    popd

    pushd speaker-identification
    echo '----------3d speaker----------'
    ./run-3d-speaker.sh
    popd

    pushd add-punctuations
    echo '----------CT Transformer----------'
    ./run-ct-transformer.sh
    echo '----------Online punctuation----------'
    ./run-online.sh
    rm -rf sherpa-onnx-online-punct-en-2024-08-06
    popd

    pushd audio-tagging
    echo '----------zipformer----------'
    ./run-zipformer.sh

    echo '----------ced----------'
    ./run-ced.sh
    popd

    pushd keyword-spotter
    ./run-zh.sh
    popd
    ;;
  vad-basic)
    pushd vad
    for vad in silero ten fire-red; do
      ./run.sh "$vad"
    done
    rm -f silero_vad.onnx ten-vad.onnx fire_red_vad.onnx
    popd

    pushd non-streaming-asr
    echo '----------VAD with paraformer----------'
    for vad in silero ten fire-red; do
      ./run-vad-with-paraformer.sh "$vad"
    done
    rm -rf sherpa-onnx-*
    popd
    ;;
  vad-ctc)
    pushd vad-with-non-streaming-asr
    echo '----------Zipformer CTC----------'
    for vad in silero ten fire-red; do
      ./run-zipformer-ctc.sh "$vad"
    done
    rm -rf sherpa-onnx-*

    echo '----------Dolphin CTC----------'
    for vad in silero ten fire-red; do
      ./run-dolphin-ctc.sh "$vad"
    done
    rm -rf sherpa-onnx-*

    echo '----------TeleSpeech CTC----------'
    for vad in silero ten fire-red; do
      ./run-telespeech-ctc.sh "$vad"
    done
    rm -rf sherpa-onnx-*
    popd
    ;;
  vad-transducer)
    pushd vad-with-non-streaming-asr
    echo "----zipformer transducer----"
    for vad in silero ten fire-red; do
      ./run-zipformer-transducer.sh "$vad"
    done
    rm -rf sherpa-onnx-*

    echo "----moonshine----"
    for vad in silero ten fire-red; do
      ./run-moonshine.sh "$vad"
    done
    rm -rf sherpa-onnx-*

    echo "----whisper----"
    for vad in silero ten fire-red; do
      ./run-whisper.sh "$vad"
    done
    rm -rf sherpa-onnx-*

    echo "----paraformer----"
    for vad in silero ten fire-red; do
      ./run-paraformer.sh "$vad"
    done
    rm -rf sherpa-onnx-*
    popd
    ;;
  vad-sensevoice)
    pushd vad-with-non-streaming-asr
    echo "----SenseVoice zh----"
    for vad in silero ten fire-red; do
      ./run-sense-voice-zh-2.sh "$vad"
    done
    for vad in silero ten fire-red; do
      ./run-sense-voice-zh.sh "$vad"
    done
    rm -rf sherpa-onnx-*

    echo "----SenseVoice en----"
    for vad in silero ten fire-red; do
      ./run-sense-voice-en.sh "$vad"
    done
    rm -rf sherpa-onnx-*

    popd
    ;;
  *)
    echo "Unknown Dart test group: $group" >&2
    exit 1
    ;;
esac
