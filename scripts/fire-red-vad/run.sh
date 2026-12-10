#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
python3 -m pip install --upgrade pip
python3 -m pip install fireredvad==0.0.2 kaldi_native_io torch onnx onnxruntime \
  soundfile kaldi-native-fbank huggingface_hub

model_dir=$(mktemp -d)
trap 'rm -rf "$model_dir"' EXIT
hf download FireRedTeam/FireRedVAD Stream-VAD/model.pth.tar Stream-VAD/cmvn.ark \
  --local-dir "$model_dir"
curl -fSL --retry 3 \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/lei-jun-test.wav \
  -o "$model_dir/test.wav"

python3 export_onnx.py --model-dir "$model_dir/Stream-VAD" \
  --output ./fire_red_vad.onnx
python3 test_onnx.py --model ./fire_red_vad.onnx --wav "$model_dir/test.wav"
python3 test_onnx.py --model ./fire_red_vad.int8.onnx --wav "$model_dir/test.wav"
