#!/usr/bin/env bash
# Copyright      2026  danielxxomg

set -ex

log() {
  # This function is from espnet
  local fname=${BASH_SOURCE[1]##*/}
  echo -e "$(date '+%Y-%m-%d %H:%M:%S') (${fname}:${BASH_LINENO[0]}:${FUNCNAME[1]}) $*"
}

# Redux is a ternary v3: v3's .nemo supplies the architecture, Redux's
# safetensors supply the packed weights, and ternary.json specifies the packing.
curl -SL -O https://huggingface.co/moondream/parakeet-redux/resolve/2bf128600aac4b16946f7ed8372e56117fe5e23b/model.safetensors
curl -SL -O https://huggingface.co/moondream/parakeet-redux/resolve/2bf128600aac4b16946f7ed8372e56117fe5e23b/tokenizer.json
curl -SL -O https://huggingface.co/moondream/parakeet-redux/resolve/2bf128600aac4b16946f7ed8372e56117fe5e23b/ternary.json
curl -SL -O https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3/resolve/541d1f99c6b0c3cd0b11a95167540bb8edefd82b/parakeet-tdt-0.6b-v3.nemo

curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/en.wav
curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/de.wav
curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fr.wav
curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/es.wav

ls -lh

precision=${PRECISION:-all}
case "$precision" in
  all|fp32|int8|int4|int2) ;;
  *) echo "Unsupported PRECISION: $precision" >&2; exit 1 ;;
esac

pip install \
  nemo_toolkit['asr'] \
  ipython \
  kaldi-native-fbank \
  librosa \
  onnx==1.23.2 \
  onnx-ir==0.2.1 \
  onnxruntime==1.31.1 \
  safetensors \
  soundfile

python3 ./export_onnx.py --precision "$precision"
ls -lh *.onnx *.weights

precisions=(fp32 int8 int4 int2)
if [[ "$precision" != all ]]; then
  precisions=("$precision")
fi

for w in en.wav de.wav fr.wav es.wav; do
  for p in "${precisions[@]}"; do
    case "$p" in
      fp32)
        encoder=encoder.onnx
        decoder=decoder.onnx
        joiner=joiner.onnx
        ;;
      int8)
        encoder=encoder.int8.onnx
        decoder=decoder.int8.onnx
        joiner=joiner.int8.onnx
        ;;
      int4)
        encoder=encoder.int4.onnx
        decoder=decoder.onnx
        joiner=joiner.onnx
        ;;
      int2)
        encoder=encoder.int2.onnx
        decoder=decoder.int8.onnx
        joiner=joiner.int8.onnx
        ;;
    esac
    echo "--- $p: $w ---"
    python3 ./test_onnx.py \
      --encoder "./$encoder" \
      --decoder "./$decoder" \
      --joiner "./$joiner" \
      --tokens ./tokens.txt \
      --wav "$w"
  done
done
