#!/usr/bin/env bash

set -ex
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"
cd dart-api-examples

echo '----------Version----------'
pushd version
./run.sh
popd

"$SCRIPT_DIR/test-dart-vad.sh"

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

pushd tts

echo '----------tts----------'
./run-pocket-en.sh
./run-kitten-en-lexicon.sh
./run-kitten-en-phonemize.sh
./run-supertonic-en.sh
./run-kokoro-zh-en-lexicon.sh
./run-kokoro-en-lexicon.sh
./run-kokoro-en-phonemize.sh
./run-matcha-zh-lexicon.sh
./run-matcha-en-lexicon.sh
./run-matcha-en-phonemize.sh
./run-zipvoice-zh-en-lexicon.sh
ls -lh *.wav
rm -rf matcha-icefall-*
rm -rf sherpa-onnx-zipvoice-*
rm -f lexicon-en-us.txt
rm *.onnx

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

popd # non-streaming-asr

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

pushd spoken-language-identification
./run-whisper.sh
popd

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

pushd machine-translation
echo '----------machine translation----------'
# The INT4 package is about 400 MB and the example really translates, so the
# log is checked instead of only checking that the example compiled.
mt_log=machine-translation.log
if ! ./run-machine-translation.sh > "$mt_log" 2>&1; then
  cat "$mt_log"
  exit 1
fi
cat "$mt_log"
grep -q '^Complete: true$' "$mt_log"
grep -Eq '^Translation: .+' "$mt_log"

# A chunk callback that returns false must stop the translation before the
# next chunk. Run it with a small source token limit so the text needs more
# than one chunk, otherwise the C API treats the last chunk as the end.
cancel_log=machine-translation-cancel.log
if ! ./run-machine-translation.sh --cancel-after-first-chunk true \
    --max-source-tokens 24 > "$cancel_log" 2>&1; then
  cat "$cancel_log"
  exit 1
fi
cat "$cancel_log"
grep -q '^Cancelled: true$' "$cancel_log"
grep -q '^Complete: false$' "$cancel_log"
grep -q '^Chunks decoded: 1$' "$cancel_log"
rm -f "$mt_log" "$cancel_log"
rm -rf sherpa-onnx-voxnexus-mt-0.6b-int4
popd
