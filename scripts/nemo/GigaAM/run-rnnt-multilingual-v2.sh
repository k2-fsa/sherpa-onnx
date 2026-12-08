#!/usr/bin/env bash

set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

python3 -m pip install \
  'gigaam[torch] @ git+https://github.com/salute-developers/GigaAM.git' \
  huggingface_hub safetensors kaldi-native-fbank librosa

hf download ai-sage/GigaAM-Multilingual-v2 --revision rnnt --local-dir source \
  config.json model.safetensors e2e_tokenizer.model raw_tokenizer.model LICENSE
cp "$script_dir/../../../LICENSE" source/LICENSE-APACHE-2.0
curl -fL https://huggingface.co/csukuangfj/tmp-files/resolve/main/GigaAM/example.wav \
  -o example.wav

python3 "$script_dir/export-onnx-rnnt-multilingual-v2.py" \
  --model-dir source --output-dir model --int8

for precision in fp32 int8; do
  d="model/$precision"
  for language in auto ru; do
    python3 "$script_dir/test-onnx-rnnt-multilingual-v2.py" \
      --model-dir "$d" --language "$language" example.wav |
      tee "$precision-$language.json" |
      python3 -c 'import json, sys; result = json.load(sys.stdin); assert result["text"].strip() and result["token_ids"], result'
  done

  cp "$script_dir/multilingual-v2/README.md" "$d/README.md"
  cp "$script_dir/test-onnx-rnnt-multilingual-v2.py" "$d/"
  (cd "$d" && shasum -a 256 ./* > SHA256SUMS)
done
