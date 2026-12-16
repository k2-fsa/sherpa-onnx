#!/usr/bin/env bash

set -ex

source ./setup.sh

model_dir=./kitten-mini-en-v0_8

if [ ! -f ./kitten-mini-en-v0_8/model.onnx ] || \
   [ ! -f ./kitten-mini-en-v0_8/voices.bin ] || \
   [ ! -f ./kitten-mini-en-v0_8/tokens.txt ]; then
  src_dir=../scripts/kitten-tts/v0_8
  (
    cd "${src_dir}"
    if ! python3 - <<'PY'
import importlib.util
import sys

sys.exit(
    0
    if importlib.util.find_spec("numpy") and importlib.util.find_spec("onnx")
    else 1
)
PY
    then
      python3 -m venv .venv
      if [ -f .venv/Scripts/activate ]; then
        . .venv/Scripts/activate
      else
        . .venv/bin/activate
      fi
      python3 -m pip install -q numpy onnx
    fi

    ./run.sh KittenML/kitten-tts-mini-0.8
  )
  rm -rf "${model_dir}"
  cp -R "${src_dir}/kitten-mini-en-v0_8" "${model_dir}"
fi

if [ ! -e ./lexicon-en-us.txt ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/lexicon-en-us.txt
fi

if [ ! -e ./tts-kitten-en-lexicon ] || [ ./tts-kitten-en-lexicon.swift -nt ./tts-kitten-en-lexicon ] || [ ./SherpaOnnx.swift -nt ./tts-kitten-en-lexicon ] || [ "$sherpa_onnx_library" -nt ./tts-kitten-en-lexicon ]; then
  swiftc \
    "${sherpa_onnx_link_flags[@]}" \
    -I "$sherpa_onnx_install_dir/include" \
    -import-objc-header ./SherpaOnnx-Bridging-Header.h \
    ./tts-kitten-en-lexicon.swift ./SherpaOnnx.swift \
    -L "$sherpa_onnx_install_dir/lib" \
    -l sherpa-onnx-c-api \
    -l onnxruntime \
    -o tts-kitten-en-lexicon
else
  echo "./tts-kitten-en-lexicon exists - skip building"
fi

./tts-kitten-en-lexicon
