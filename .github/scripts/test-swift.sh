#!/usr/bin/env bash

set -ex
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"
echo "pwd: $PWD"

cd swift-api-examples
ls -lh

./run-test-version.sh

./run-vosk-offline.sh
./run-vosk-online.sh
cleanup_model_files

./run-forced-alignment-english.sh
grep -q 'name = "phones"' en.TextGrid
grep -q 'name = "words"' en.TextGrid
cat en.TextGrid

./run-forced-alignment-chinese.sh
grep -q 'name = "phones"' zh.TextGrid
grep -q 'name = "words"' zh.TextGrid
cat zh.TextGrid

mkdir -p test-forced-alignment-english test-forced-alignment-chinese
cp english-mfa-v3.1.0/en.wav test-forced-alignment-english/
mv en.TextGrid test-forced-alignment-english/
cp zh-aishell3-pinyin/zh.wav test-forced-alignment-chinese/
mv zh.TextGrid test-forced-alignment-chinese/

if command -v python3 >/dev/null 2>&1; then
  python3 ../python-api-examples/textgrid-to-word-wavs.py \
    --wav test-forced-alignment-english/en.wav \
    --textgrid test-forced-alignment-english/en.TextGrid \
    --out-dir test-forced-alignment-english/word-clips-en
  python3 ../python-api-examples/textgrid-to-word-wavs.py \
    --wav test-forced-alignment-chinese/zh.wav \
    --textgrid test-forced-alignment-chinese/zh.TextGrid \
    --out-dir test-forced-alignment-chinese/word-clips-zh
else
  echo "Python is not available; skipping the word clips"
fi

cleanup_model_files

./run-speech-enhancement-voxlock.sh
./run-speech-enhancement-voxlock-with-voice-sample.sh
./run-online-speech-enhancement-voxlock.sh
./run-online-speech-enhancement-voxlock-with-voice-sample.sh
cleanup_model_files

./run-tts-pocket-en.sh
ls -lh
cleanup_model_files

./run-tts-supertonic-en.sh
ls -lh
cleanup_model_files

./run-tts-kitten-en-lexicon.sh
ls -lh
cleanup_model_files

./run-tts-vits-lexicon.sh
ls -lh
cleanup_model_files

./run-tts-kokoro-zh-en-lexicon.sh
ls -lh
cleanup_model_files

./run-tts-kokoro-en-lexicon.sh
ls -lh
cleanup_model_files

./run-tts-matcha-zh-lexicon.sh
ls -lh
cleanup_model_files

./run-tts-matcha-en-lexicon.sh
ls -lh
cleanup_model_files

./run-tts-zipvoice-lexicon.sh
ls -lh
cleanup_model_files
rm -f lexicon-en-us.txt

./run-cohere-transcribe.sh
cleanup_model_files

./run-source-separation-spleeter.sh
cleanup_model_files
rm vocals.wav accompaniment.wav

./run-source-separation-uvr.sh
cleanup_model_files
rm uvr-vocals.wav uvr-non-vocals.wav
rm -f qi-feng-le-zh.wav

./run-qwen3-asr.sh
cleanup_model_files

./run-moonshine-v2-asr.sh
cleanup_model_files

./run-fire-red-asr-ctc.sh
cleanup_model_files

./run-w2v-bert-ctc.sh
cleanup_model_files

./run-medasr-ctc-asr.sh
cleanup_model_files

./run-funasr-nano-asr.sh
cleanup_model_files

./run-omnilingual-asr-ctc-asr.sh
cleanup_model_files

./run-decode-file-t-one-streaming.sh
cleanup_model_files

./run-compute-speaker-embeddings.sh
cleanup_model_files
rm -f fangjun-sr-1.wav fangjun-sr-2.wav leijun-sr-1.wav

./run-wenet-ctc-asr.sh
cleanup_model_files

./run-zipformer-ctc-asr.sh
cleanup_model_files

./run-zipformer-ctc-hlg.sh
cleanup_model_files

./run-decode-file-sense-voice-with-hr.sh
cleanup_model_files
rm -rf dict lexicon.txt replace.fst test-hr.wav

./run-dolphin-ctc-asr.sh
cleanup_model_files

./run-speech-enhancement-gtcrn.sh
cleanup_model_files
./run-speech-enhancement-dpdfnet.sh
cleanup_model_files
./run-online-speech-enhancement-gtcrn.sh
cleanup_model_files
./run-online-speech-enhancement-dpdfnet.sh
cleanup_model_files
ls -lh *.wav

./run-fire-red-asr.sh
cleanup_model_files

./run-speaker-diarization.sh
cleanup_model_files
rm -f 0-four-speakers-zh.wav

./run-add-punctuations.sh
rm ./add-punctuations
cleanup_model_files

./run-add-punctuations-online.sh
rm ./add-punctuation-online
cleanup_model_files

./run-keyword-spotting-from-file.sh
rm ./keyword-spotting-from-file
cleanup_model_files

./run-streaming-hlg-decode-file.sh
rm ./streaming-hlg-decode-file
cleanup_model_files

./run-spoken-language-identification.sh
cleanup_model_files

mkdir -p /Users/fangjun/Desktop
pushd /Users/fangjun/Desktop
download https://huggingface.co/csukuangfj/test-data/resolve/main/Obama.wav
ls -lh
popd

./run-generate-subtitles-ten-vad.sh

./run-generate-subtitles.sh
cleanup_model_files

ls -lh /Users/fangjun/Desktop
cat /Users/fangjun/Desktop/Obama.srt

rm /Users/fangjun/Desktop/Obama.wav

./run-decode-file.sh
rm decode-file
sed -i.bak  '20d' ./decode-file.swift
./run-decode-file.sh

./run-decode-file-non-streaming.sh
cleanup_model_files

ls -lh
