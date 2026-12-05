#!/usr/bin/env bash

set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 || ( $# -eq 2 && ${2:-} != --smoke ) ]]; then
  echo "Usage: $0 WORK_DIR [--smoke]" >&2
  exit 2
fi

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd "$script_dir/../../.." && pwd)
mkdir -p "$1"
cd "$1"
if [[ -e model ]]; then
  echo "The output directory $PWD/model already exists" >&2
  exit 1
fi

gigaam_revision=e9bbf2e773eedd217c6f0d3b89b9728c41332b7d
model_revision=c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8
sample_revision=b05ba5ae1fa5c44882ad099397e8a28034ad6e29

if [[ $(uname -s) == Linux ]]; then
  python3 -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch==2.10.0+cpu torchaudio==2.10.0+cpu
else
  python3 -m pip install --no-cache-dir torch==2.10.0 torchaudio==2.10.0
fi
python3 -m pip install --no-cache-dir \
  "gigaam @ git+https://github.com/salute-developers/GigaAM.git@$gigaam_revision" \
  numpy==2.5.1 onnx==1.19.1 onnxruntime==1.23.2 sentencepiece==0.2.2 \
  omegaconf==2.3.1 safetensors==0.8.0 soundfile==0.14.0 kaldi-native-fbank==1.23.3

mkdir -p source
base="https://huggingface.co/ai-sage/GigaAM-Multilingual-v2/resolve/$model_revision"
for file in config.json model.safetensors e2e_tokenizer.model raw_tokenizer.model LICENSE; do
  if [[ ! -f "source/$file" ]]; then
    curl -fsSL --retry 3 "$base/$file" -o "source/$file.download"
    mv "source/$file.download" "source/$file"
  fi
done
cp "$repo_dir/LICENSE" source/LICENSE-APACHE-2.0
curl -fsSL --retry 3 "https://huggingface.co/csukuangfj/tmp-files/resolve/$sample_revision/GigaAM/example.wav" -o example.wav

sha256sum --check <<'SUMS'
a5d0b02874ba2956558a43a230b74faa71ae4dc491c26b68caf4f6c3cc862dda  source/config.json
1ea6b24faa308791b02e6916450a63b2a2ff401a7d890e08deaf34fc2acfe869  source/model.safetensors
3b049685e51a893350452f31613b47f4bd7640857f53facdf32266de82df3c0a  source/e2e_tokenizer.model
c51fe228b747218891e3facdaeda12957065f4238452c377f38f76d3c2d4c423  source/raw_tokenizer.model
d02ed0afc408cb4ed5eb34b233096ad8c3db8b6751cd9385276a6725dbf92925  source/LICENSE
cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30  source/LICENSE-APACHE-2.0
d8aaaa18a5098d7c6de0595ae7ac1e64cacd0d4022af3595213bdaf23be77e69  example.wav
SUMS

export_options=(--language ru)
precisions=(fp32)
if [[ ${2:-} != --smoke ]]; then
  export_options=(--int8)
  precisions+=(int8)
  languages=$(python3 -c 'import json; print(*json.load(open("source/config.json"))["cfg"]["language_conditioning"]["languages"], sep="\n")')
  while IFS= read -r language; do
    export_options+=(--language "$language")
  done <<< "$languages"
fi

python3 "$script_dir/export-onnx-rnnt-multilingual-v2.py" \
  --model-dir source --output-dir model "${export_options[@]}"

for precision in "${precisions[@]}"; do
  d="model/$precision"
  cp "$script_dir/README-multilingual-v2.md" "$d/README.md"
  cp "$script_dir/test-onnx-rnnt-multilingual-v2.py" "$d/"

  for language in auto ru; do
    python3 "$d/test-onnx-rnnt-multilingual-v2.py" \
      --model-dir "$d" --language "$language" example.wav |
      tee "$precision-$language.json" |
      python3 -c 'import json, sys; result = json.load(sys.stdin); assert result["text"].strip() and result["token_ids"], result'
  done

  (
    cd "$d"
    sha256sum ./*.onnx ./encoder.weights.data ./tokens.txt ./tokenizer.model ./mel.npz \
      ./LICENSE ./LICENSE-APACHE-2.0 ./NOTICE ./README.md \
      ./test-onnx-rnnt-multilingual-v2.py > SHA256SUMS
    sha256sum --check SHA256SUMS
  )
done
