#!/usr/bin/env bash
# Copyright    2026  Bill Sun

set -ex

# ZIPA small, CTC
revision=dfe87c97662606fa6db90ad06f627d4363314744

for f in model.onnx model.int8.onnx tokens.txt; do
  if [ ! -f ./$f ]; then
    curl -fSL --output ./$f.tmp https://huggingface.co/anyspeech/zipa-small-crctc-500k/resolve/$revision/$f
    mv ./$f.tmp ./$f
  fi
done

waves=(
en-16k.wav
int16-1-channel-zh.wav
de.wav
)

for w in ${waves[@]}; do
  if [ ! -f ./$w ]; then
    curl -fSL --output ./$w.tmp https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$w
    mv ./$w.tmp ./$w
  fi
done

python3 ./add_meta_data.py

for m in model.onnx model.int8.onnx; do
  for w in ${waves[@]}; do
    python3 ./test.py --model ./$m --tokens ./tokens.txt --wave ./$w
  done
done
