#!/usr/bin/env bash
# Copyright 2026 Agoro Oluwatimilehin (agorotimilehin05@gmail.com)

set -ex

# transformers >= 5.27.0 is needed for cohere_asr_v2 support
pip install "torch" "transformers>=5.27.0" onnx onnxruntime soundfile

if [ ! -d ./cohere-transcribe-2.0-nano ]; then
  python3 -c "from huggingface_hub import snapshot_download; snapshot_download('CohereLabs/cohere-transcribe-2.0-nano', local_dir='./cohere-transcribe-2.0-nano')"
fi

python3 ./export_onnx.py \
  --model-dir ./cohere-transcribe-2.0-nano \
  --output-dir ./onnx \
  --quantize

python3 ./test_onnx.py \
  --model-dir ./cohere-transcribe-2.0-nano \
  --onnx-dir ./onnx

ls -lh ./onnx
