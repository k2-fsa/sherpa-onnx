#!/usr/bin/env bash

set -ex
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"
cd dotnet-examples/

run_vad_example() {
  local example="$1"
  local runner
  pushd "$example"
  for runner in ./run-silero-vad.sh ./run-ten-vad.sh ./run-fire-red-vad.sh; do
    echo "===== $example: $runner ====="
    "$runner"
    rm -f silero_vad.onnx ten-vad.onnx fire_red_vad.onnx
  done
  cleanup_model_files
  popd
}

cd ./version-test
./run.sh
cleanup_model_files
ls -lh

cd ../offline-machine-translation
./run.sh --test
cleanup_model_files
ls -lh

cd ../non-streaming-vosk-decode-files
./run.sh
cleanup_model_files
ls -lh

cd ../streaming-vosk-decode-files
./run.sh
cleanup_model_files
ls -lh

# Forced alignment
cd ../forced-alignment-english
./run.sh
cleanup_model_files
ls -lh

cd ../forced-alignment-chinese
./run.sh
cleanup_model_files
ls -lh

cd ../speech-enhancement-voxlock
./run.sh
cleanup_model_files
ls -lh

cd ../speech-enhancement-voxlock-with-voice-sample
./run.sh
cleanup_model_files
ls -lh

cd ../streaming-speech-enhancement-voxlock
./run.sh
cleanup_model_files
ls -lh

cd ../streaming-speech-enhancement-voxlock-with-voice-sample
./run.sh
cleanup_model_files
ls -lh

cd ../kitten-tts-lexicon
./run-kitten-lexicon.sh
cleanup_model_files
ls -lh
rm -f lexicon-en-us.txt

cd ../kitten-tts-phonemize
./run-kitten-phonemize.sh
cleanup_model_files
ls -lh

cd ../kokoro-tts-lexicon
./run-kokoro-lexicon.sh
cleanup_model_files
ls -lh
rm -f lexicon-en-us.txt

cd ../kokoro-tts-phonemize
./run-kokoro-phonemize.sh
cleanup_model_files
ls -lh

cd ../offline-tts-lexicon
./run-matcha-zh-lexicon.sh
cleanup_model_files
ls -lh *.wav
./run-matcha-en-lexicon.sh
cleanup_model_files
ls -lh *.wav
./run-aishell3-lexicon.sh
cleanup_model_files
ls -lh *.wav
./run-piper-lexicon.sh
cleanup_model_files
ls -lh *.wav
./run-piper-vi-lexicon.sh
cleanup_model_files
ls -lh *.wav
./run-hf-fanchen-lexicon.sh
cleanup_model_files
ls -lh *.wav
ls -lh
rm -rf vietnamese-tn
rm -f lexicon-en-us.txt lexicon-vi.txt

cd ../offline-tts-phonemize
./run-piper-phonemize.sh
cleanup_model_files
ls -lh *.wav
./run-matcha-en-phonemize.sh
cleanup_model_files
ls -lh *.wav
ls -lh

cd ../pocket-tts-zero-shot
./run.sh
cleanup_model_files
ls -lh

cd ../supertonic-tts
./run.sh
cleanup_model_files
ls -lh

cd ../zipvoice-tts-lexicon
./run-lexicon.sh
cleanup_model_files
ls -lh
rm -f lexicon-en-us.txt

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
cleanup_model_files
ls -lh

run_vad_example ../vad-non-streaming-qwen3-asr

cd ../non-streaming-qwen3-asr-decode-files
./run.sh
cleanup_model_files
ls -lh

cd ..

cd ./source-separation-spleeter
./run.sh
cleanup_model_files
ls -lh

cd ../source-separation-uvr
./run.sh
cleanup_model_files
ls -lh

cd ../non-streaming-moonshine-v2-decode-files
./run.sh
cleanup_model_files

cd ../offline-decode-files

./run-fire-red-asr-ctc.sh
cleanup_model_files

./run-w2v-bert-ctc.sh
cleanup_model_files

./run-medasr-ctc.sh
cleanup_model_files

./run-omnilingual-asr-ctc.sh
cleanup_model_files

./run-wenet-ctc.sh
cleanup_model_files

./run-zipformer-ctc.sh
cleanup_model_files

./run-dolphin-ctc.sh
cleanup_model_files

./run-fire-red-asr.sh
cleanup_model_files

./run-moonshine.sh
cleanup_model_files

./run-sense-voice-ctc.sh
cleanup_model_files

./run-paraformer-itn.sh
cleanup_model_files

./run-telespeech-ctc.sh
cleanup_model_files

./run-nemo-ctc.sh
cleanup_model_files

./run-paraformer.sh
cleanup_model_files

./run-zipformer.sh
cleanup_model_files

./run-hotwords.sh
cleanup_model_files

./run-whisper.sh
cleanup_model_files

# ./run-whisper-large-v3.sh
# rm -rf sherpa-onnx-*

./run-tdnn-yesno.sh
cleanup_model_files

run_vad_example ../vad-non-streaming-funasr-nano

cd ../non-streaming-funasr-nano-decode-files
./run.sh
cleanup_model_files
ls -lh


cd ../offline-audio-tagging
./run.sh
cleanup_model_files
ls -lh

run_vad_example ../vad-non-streaming-asr-paraformer

run_vad_example ../vad
run_vad_example ../vad-with-sense-voice

cd ../non-streaming-canary-decode-files

./run.sh
cleanup_model_files
ls -lh

cd ../speech-enhancement-gtcrn
./run.sh
cleanup_model_files
ls -lh

cd ../speech-enhancement-dpdfnet
./run.sh
cleanup_model_files
ls -lh

cd ../streaming-speech-enhancement-gtcrn
./run.sh
cleanup_model_files
ls -lh

cd ../streaming-speech-enhancement-dpdfnet
./run.sh
cleanup_model_files
ls -lh

cd ../offline-speaker-diarization
./run.sh
cleanup_model_files
rm -fv *.wav

cd ../keyword-spotting-from-files
./run.sh
cleanup_model_files

cd ../online-decode-files
./run-t-one-ctc.sh
cleanup_model_files

./run-transducer-itn.sh
cleanup_model_files

./run-zipformer2-ctc.sh
cleanup_model_files

./run-transducer.sh
cleanup_model_files

./run-paraformer.sh
cleanup_model_files

cd ../offline-punctuation
./run.sh
cleanup_model_files

cd ../online-punctuation
./run.sh
cleanup_model_files

cd ../speaker-identification
./run.sh
cleanup_model_files

cd ../streaming-hlg-decoding/
./run.sh
cleanup_model_files

cd ../offline-zipformer-ctc-hlg/
./run.sh
cleanup_model_files

cd ../spoken-language-identification
./run.sh
cleanup_model_files
