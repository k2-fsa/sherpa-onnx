#!/usr/bin/env bash

set -ex

function install_gigaam() {
  # GigaAM-v4 needs torch>=2.6 and numpy 2
  python3 -m pip install torch torchaudio
  python3 -m pip install -qq onnx onnxruntime kaldi-native-fbank soundfile librosa

  BRANCH='main'
  python3 -m pip install git+https://github.com/salute-developers/GigaAM.git@$BRANCH#egg=gigaam
}

function download_files() {
  curl -SL -O https://huggingface.co/csukuangfj/tmp-files/resolve/main/GigaAM/example.wav
  curl -SL -O https://raw.githubusercontent.com/salute-developers/GigaAM/main/LICENSE
}

install_gigaam
download_files

python3 ./export-onnx-rnnt-v4-punct.py
ls -lh
python3 ./test-onnx-rnnt.py
