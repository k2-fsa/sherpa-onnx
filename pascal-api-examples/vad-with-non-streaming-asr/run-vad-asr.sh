#!/usr/bin/env bash

set -ex

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
SHERPA_ONNX_DIR=$(cd $SCRIPT_DIR/../.. && pwd)

echo "SHERPA_ONNX_DIR: $SHERPA_ONNX_DIR"

if [[ ! -f ../../build/install/lib/libsherpa-onnx-c-api.dylib  && ! -f ../../build/install/lib/libsherpa-onnx-c-api.so && ! -f ../../build/install/lib/sherpa-onnx-c-api.dll ]]; then
  mkdir -p ../../build
  pushd ../../build
  cmake \
    -DCMAKE_INSTALL_PREFIX=./install \
    -DSHERPA_ONNX_ENABLE_PYTHON=OFF \
    -DSHERPA_ONNX_ENABLE_TESTS=OFF \
    -DSHERPA_ONNX_ENABLE_CHECK=OFF \
    -DBUILD_SHARED_LIBS=ON \
    -DSHERPA_ONNX_ENABLE_PORTAUDIO=OFF \
    ..

  cmake --build . --target install --config Release
  popd
fi

for vad_model in silero_vad.onnx ten-vad.onnx fire_red_vad.onnx; do
  if [[ ! -f ./$vad_model ]]; then
    curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$vad_model
  fi
done

for wav in Obama.wav lei-jun-test.wav; do
  if [[ ! -f ./$wav ]]; then
    curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$wav
  fi
done

if [[ ! -f ./sherpa-onnx-whisper-tiny.en/tiny.en-tokens.txt ]]; then
  curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-tiny.en.tar.bz2

  tar xvf sherpa-onnx-whisper-tiny.en.tar.bz2
  rm sherpa-onnx-whisper-tiny.en.tar.bz2
fi

if [[ ! -f ./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/tokens.txt ]]; then
  curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2
  tar xvf sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2
  rm sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2
fi

fpc \
  -dSHERPA_ONNX_USE_SHARED_LIBS \
  -Fu$SHERPA_ONNX_DIR/sherpa-onnx/pascal-api \
  -Fl$SHERPA_ONNX_DIR/build/install/lib \
  ./vad_asr.pas

export LD_LIBRARY_PATH=$SHERPA_ONNX_DIR/build/install/lib:$LD_LIBRARY_PATH
export DYLD_LIBRARY_PATH=$SHERPA_ONNX_DIR/build/install/lib:$DYLD_LIBRARY_PATH

whisper_dir=./sherpa-onnx-whisper-tiny.en
sense_voice_dir=./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17

run_whisper() {
  local vad="$1"
  local vad_model="$2"
  ./vad_asr \
    --input ./Obama.wav \
    --vad "$vad" \
    --vad-model "$vad_model" \
    --asr whisper \
    --encoder "$whisper_dir/tiny.en-encoder.int8.onnx" \
    --decoder "$whisper_dir/tiny.en-decoder.int8.onnx" \
    --tokens "$whisper_dir/tiny.en-tokens.txt"
}

run_sense_voice() {
  local vad="$1"
  local vad_model="$2"
  ./vad_asr \
    --input ./lei-jun-test.wav \
    --vad "$vad" \
    --vad-model "$vad_model" \
    --asr sense-voice \
    --model "$sense_voice_dir/model.int8.onnx" \
    --tokens "$sense_voice_dir/tokens.txt"
}

run_whisper silero ./silero_vad.onnx
run_whisper ten ./ten-vad.onnx
run_whisper fire-red ./fire_red_vad.onnx

run_sense_voice silero ./silero_vad.onnx
run_sense_voice ten ./ten-vad.onnx
run_sense_voice fire-red ./fire_red_vad.onnx
