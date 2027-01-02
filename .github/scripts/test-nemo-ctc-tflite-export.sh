#!/usr/bin/env bash

set -e

log() {
  # This function is from espnet
  local fname=${BASH_SOURCE[1]##*/}
  echo -e "$(date '+%Y-%m-%d %H:%M:%S') (${fname}:${BASH_LINENO[0]}:${FUNCNAME[1]}) $*"
}

cd scripts/nemo/fast-conformer-hybrid-transducer-ctc

# parakeet-tdt_ctc-110m is the smallest pre-trained NeMo CTC model that
# run-ctc-non-streaming.sh exports. We compare the .tflite model with the
# ONNX model that sherpa-onnx releases for it.
name=parakeet-tdt_ctc-110m
d=sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000

log "Download the released ONNX model of $name"
curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$d.tar.bz2
tar xf $d.tar.bz2
rm $d.tar.bz2
ls -lh $d $d/test_wavs

log "Export $name to a .tflite model with two fixed lengths: 5 and 10 seconds"
./export-tflite-ctc-non-streaming.py \
  --model $name \
  --lengths 5,10 \
  --output ./model.tflite

ls -lh ./model.tflite ./tokens.txt

log "Check tokens.txt against the released one"
diff ./tokens.txt $d/tokens.txt

log "Check the signatures of model.tflite"
python3 - <<'EOF'
from ai_edge_litert.compiled_model import CompiledModel

# One signature per --lengths entry: 5 s and 10 s, i.e. 500 and 1000 input
# rows. 1.wav is shorter than 5 s, so --check-padding below compares the
# two signatures on it.
model = CompiledModel.from_file("model.tflite")
rows = sorted(
    int(model.get_input_tensor_details(name)["input_features"]["shape"][1])
    for name in model.get_signature_list()
)
assert rows == [500, 1000], rows
print("signatures", rows, "are as expected")
EOF

log "Test the .tflite model on CPU: every signature, and against the .onnx model"
./test-tflite-ctc-non-streaming.py \
  --model ./model.tflite \
  --tokens ./tokens.txt \
  --onnx $d/model.onnx \
  --check-padding \
  $d/test_wavs/0.wav \
  $d/test_wavs/1.wav

rm -rf ./model.tflite ./tokens.txt $d
