#!/usr/bin/env bash

set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source ./test-common.sh

if [ ! -f ./vits-piper-en_US-amy-low/en_US-amy-low.onnx ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-en_US-amy-low.tar.bz2
  tar xf vits-piper-en_US-amy-low.tar.bz2
  rm vits-piper-en_US-amy-low.tar.bz2
fi

if [ ! -f ./kokoro-en-v0_19/model.onnx ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-en-v0_19.tar.bz2
  tar xf kokoro-en-v0_19.tar.bz2
  rm kokoro-en-v0_19.tar.bz2
fi

if [ ! -f ./kitten-nano-en-v0_1-fp16/model.fp16.onnx ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kitten-nano-en-v0_1-fp16.tar.bz2
  tar xf kitten-nano-en-v0_1-fp16.tar.bz2
  rm kitten-nano-en-v0_1-fp16.tar.bz2
fi

if [ ! -f ./vits-piper-de_DE-glados-low/de_DE-glados-low.onnx ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-de_DE-glados-low.tar.bz2
  tar xf vits-piper-de_DE-glados-low.tar.bz2
  rm vits-piper-de_DE-glados-low.tar.bz2
fi

setupPhonemize

out_filename=test_tts_phonemize.jar
kotlinc-jvm -include-runtime -cp "$PIPER_JVM_JAR" -d $out_filename \
  test_tts_phonemize.kt \
  Tts.kt \
  faked-asset-manager.kt \
  faked-log.kt

ls -lh $out_filename

java -Djava.library.path=../build/lib \
  -cp "$out_filename$piper_sep$PIPER_CLASSPATH" \
  com.k2fsa.sherpa.onnx.Test_tts_phonemizeKt
