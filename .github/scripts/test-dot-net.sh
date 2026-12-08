#!/usr/bin/env bash

set -ex
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"
cd dotnet-examples/

cd ./version-test
./run.sh
ls -lh

# forced alignment first among the feature tests, so its problems surface
# as early as possible
cd ../forced-alignment-english
./run.sh
ls -lh

cd ../forced-alignment-chinese
./run.sh
ls -lh
rm -rf ./english-mfa-v3.1.0 ./zh-aishell3-pinyin

cd ../speech-enhancement-voxlock
./run.sh
ls -lh

cd ../speech-enhancement-voxlock-with-voice-sample
./run.sh
ls -lh

cd ../streaming-speech-enhancement-voxlock
./run.sh
ls -lh

cd ../streaming-speech-enhancement-voxlock-with-voice-sample
./run.sh
ls -lh

cd ../kitten-tts-lexicon
./run-kitten-lexicon.sh
ls -lh
rm -rf kitten-nano-en-v0_1-fp16
rm -f lexicon-en-us.txt

cd ../kitten-tts-phonemize
./run-kitten-phonemize.sh
ls -lh
rm -rf kitten-nano-en-v0_1-fp16

cd ../kokoro-tts-lexicon
./run-kokoro-lexicon.sh
ls -lh
rm -f lexicon-en-us.txt

cd ../kokoro-tts-phonemize
./run-kokoro-phonemize.sh
ls -lh

cd ../offline-tts-lexicon
./run-matcha-zh-lexicon.sh
ls -lh *.wav
./run-matcha-en-lexicon.sh
ls -lh *.wav
./run-aishell3-lexicon.sh
ls -lh *.wav
./run-piper-lexicon.sh
ls -lh *.wav
./run-piper-vi-lexicon.sh
ls -lh *.wav
./run-hf-fanchen-lexicon.sh
ls -lh *.wav
ls -lh
rm -rf vietnamese-tn
rm -f lexicon-en-us.txt lexicon-vi.txt

cd ../offline-tts-phonemize
./run-piper-phonemize.sh
ls -lh *.wav
./run-matcha-en-phonemize.sh
ls -lh *.wav
ls -lh

cd ../pocket-tts-zero-shot
./run.sh
ls -lh
rm -rf sherpa-onnx-pocket-*

cd ../supertonic-tts
./run.sh
ls -lh
rm -rf sherpa-onnx-supertonic-*

cd ../zipvoice-tts-lexicon
./run-lexicon.sh
ls -lh
rm -rf sherpa-onnx-zipvoice-*
rm -f vocos_24khz.onnx lexicon-en-us.txt

pushd ../..

mkdir tts

cp -v dotnet-examples/kokoro-tts-lexicon/*.wav ./tts
cp -v dotnet-examples/kokoro-tts-phonemize/*.wav ./tts
cp -v dotnet-examples/kitten-tts-lexicon/*.wav ./tts
cp -v dotnet-examples/kitten-tts-phonemize/*.wav ./tts
cp -v dotnet-examples/offline-tts-lexicon/*.wav ./tts
cp -v dotnet-examples/offline-tts-phonemize/*.wav ./tts
cp -v dotnet-examples/supertonic-tts/*.wav ./tts
cp -v dotnet-examples/zipvoice-tts-lexicon/*.wav ./tts
popd

cd ../non-streaming-cohere-transcribe-decode-files
./run.sh
ls -lh
rm -rf sherpa-onnx-cohere-transcribe-*

cd ../vad-non-streaming-qwen3-asr
./run-ten-vad.sh
rm -fv *.onnx

./run.sh
rm -fv *.onnx

cd ../non-streaming-qwen3-asr-decode-files
./run.sh
ls -lh
rm -rf sherpa-onnx-qwen3-*

cd ..

cd ./source-separation-spleeter
./run.sh
ls -lh
rm -rf sherpa-onnx-spleeter-*

cd ../source-separation-uvr
./run.sh
ls -lh
rm -f UVR-MDX-NET-Voc_FT.onnx

cd ../non-streaming-moonshine-v2-decode-files
./run.sh
rm -rf sherpa-onnx-moonshine-*

cd ../offline-decode-files

./run-fire-red-asr-ctc.sh
rm -rf sherpa-onnx-fire-*

./run-w2v-bert-ctc.sh
rm -rf sherpa-onnx-w2v-*

./run-medasr-ctc.sh
rm -rf sherpa-onnx-*

./run-omnilingual-asr-ctc.sh
rm -rf sherpa-onnx-*

./run-wenet-ctc.sh
rm -rf sherpa-onnx-*

./run-zipformer-ctc.sh
rm -rf sherpa-onnx-*

./run-dolphin-ctc.sh
rm -rf sherpa-onnx-dolphin-base-ctc-multi-lang-int8-2025-04-02

./run-fire-red-asr.sh
rm -rf sherpa-onnx-fire-red-asr-*

./run-moonshine.sh
rm -rf sherpa-onnx-*

./run-sense-voice-ctc.sh
rm -rf sherpa-onnx-*

./run-paraformer-itn.sh
rm -rf sherpa-onnx-*

./run-telespeech-ctc.sh
rm -rf sherpa-onnx-*

./run-nemo-ctc.sh
rm -rf sherpa-onnx-*

./run-paraformer.sh
rm -rf sherpa-onnx-*

./run-zipformer.sh
rm -rf sherpa-onnx-*

./run-hotwords.sh
rm -rf sherpa-onnx-*

./run-whisper.sh
rm -rf sherpa-onnx-*

# ./run-whisper-large-v3.sh
# rm -rf sherpa-onnx-*

./run-tdnn-yesno.sh
rm -rf sherpa-onnx-*

cd ../vad-non-streaming-funasr-nano
./run-ten-vad.sh
rm -fv *.onnx

./run.sh
rm -fv *.onnx

cd ../non-streaming-funasr-nano-decode-files
./run.sh
ls -lh
rm -rf sherpa-onnx-funasr-*


cd ../offline-audio-tagging
./run.sh
ls -lh
rm -rf sherpa-onnx-*

cd ../vad-non-streaming-asr-paraformer
./run-ten-vad.sh
rm -fv *.onnx

./run.sh
rm -fv *.onnx

cd ../non-streaming-canary-decode-files

./run.sh
ls -lh
rm -rf sherpa-onnx-nemo-*

cd ../speech-enhancement-gtcrn
./run.sh
ls -lh

cd ../speech-enhancement-dpdfnet
./run.sh
ls -lh

cd ../streaming-speech-enhancement-gtcrn
./run.sh
ls -lh

cd ../streaming-speech-enhancement-dpdfnet
./run.sh
ls -lh

cd ../offline-speaker-diarization
./run.sh
rm -rfv *.onnx
rm -fv *.wav
rm -rfv sherpa-onnx-pyannote-*

cd ../keyword-spotting-from-files
./run.sh

cd ../online-decode-files
./run-t-one-ctc.sh
rm -rf sherpa-onnx-*

./run-transducer-itn.sh
rm -rf sherpa-onnx-*

./run-zipformer2-ctc.sh
rm -rf sherpa-onnx-*

./run-transducer.sh
rm -rf sherpa-onnx-*

./run-paraformer.sh
rm -rf sherpa-onnx-*

cd ../offline-punctuation
./run.sh
rm -rf sherpa-onnx-*

cd ../online-punctuation
./run.sh
rm -rf sherpa-onnx-online-punct-en-2024-08-06

cd ../speaker-identification
./run.sh

cd ../streaming-hlg-decoding/
./run.sh
rm -rf sherpa-onnx-*

cd ../offline-zipformer-ctc-hlg/
./run.sh
rm -rf sherpa-onnx-*

cd ../spoken-language-identification
./run.sh
rm -rf sherpa-onnx-*
