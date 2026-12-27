#!/usr/bin/env bash
set -euxo pipefail
cd "$(dirname "$0")"

python3 download.py
rm -rf onnx onnx-int4 onnx-int8
python3 export_onnx.py --model-dir VoxNexus-MT-0.6B --output-dir onnx --verify
python3 quantize_int8.py --model-dir onnx --output-dir onnx-int8
python3 quantize_int4.py --model-dir onnx --output-dir onnx-int4
for d in onnx onnx-int8 onnx-int4; do
  python3 share_external_weights.py --directory "$d"
done
python3 test_onnx.py --model-dir onnx --source eng_Latn --target zho_Hans
python3 test_onnx.py --model-dir onnx-int8 --source eng_Latn --target zho_Hans
python3 test_onnx.py --model-dir onnx-int4 --source eng_Latn --target zho_Hans

int8=sherpa-onnx-voxnexus-mt-0.6b-int8
int4=sherpa-onnx-voxnexus-mt-0.6b-int4
fp32=sherpa-onnx-voxnexus-mt-0.6b
rm -rf "$int8" "$int4" "$fp32"
mkdir -p "$int8" "$int4" "$fp32"
cp -av onnx-int8/* "$int8/"
cp -av onnx-int4/* "$int4/"
cp -av onnx/* "$fp32/"
for d in "$int8" "$int4" "$fp32"; do
  cp -av README.md "$d/README.md"
  cp -av VoxNexus-MT-0.6B/README.md "$d/original-README.md"
  echo "--- $d ---"
  du -h "$d"/*.onnx "$d"/*.data
  tar cjf "$d.tar.bz2" "$d"
done
ls -lh *.tar.bz2
