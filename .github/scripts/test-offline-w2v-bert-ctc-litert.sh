#!/usr/bin/env bash

set -e

log() {
  # This function is from espnet
  local fname=${BASH_SOURCE[1]##*/}
  echo -e "$(date '+%Y-%m-%d %H:%M:%S') (${fname}:${BASH_LINENO[0]}:${FUNCNAME[1]}) $*"
}

echo "EXE is $EXE"
echo "PATH: $PATH"

which $EXE

cd scripts/w2v-bert

log "Create a tiny randomly initialized w2v-BERT CTC model and two test waves"

# A real checkpoint is too large to convert to a .tflite model in CI, so we
# test with a model that has the same architecture but only a few thousand
# random weights. Its transcripts are meaningless; what we check below is
# that sherpa-onnx gives the same transcripts as the Python API of LiteRT.
python3 - <<'EOF'
import json

import numpy as np
import soundfile as sf
import torch
from transformers import (
    SeamlessM4TFeatureExtractor,
    Wav2Vec2BertConfig,
    Wav2Vec2BertForCTC,
    Wav2Vec2BertProcessor,
    Wav2Vec2CTCTokenizer,
)

tokens = ["a", "b", "c", "d", "e", "|", "<unk>", "<pad>"]
with open("vocab.json", "w") as f:
    json.dump({t: i for i, t in enumerate(tokens)}, f)

tokenizer = Wav2Vec2CTCTokenizer(
    "vocab.json", unk_token="<unk>", pad_token="<pad>", word_delimiter_token="|"
)
feature_extractor = SeamlessM4TFeatureExtractor(
    feature_size=80, num_mel_bins=80, sampling_rate=16000, padding_value=0.0
)
Wav2Vec2BertProcessor(
    feature_extractor=feature_extractor, tokenizer=tokenizer
).save_pretrained("./tiny-w2v-bert")

config = Wav2Vec2BertConfig(
    vocab_size=len(tokens),
    hidden_size=32,
    num_hidden_layers=2,
    num_attention_heads=2,
    intermediate_size=48,
    feature_projection_input_dim=160,
    conv_depthwise_kernel_size=5,
    add_adapter=True,
    num_adapter_layers=1,
    adapter_kernel_size=3,
    adapter_stride=2,
    output_hidden_size=32,
    pad_token_id=tokens.index("<pad>"),
)
torch.manual_seed(20261221)
Wav2Vec2BertForCTC(config).save_pretrained("./tiny-w2v-bert")

rng = np.random.default_rng(20261221)
for name, seconds in (("short.wav", 0.6), ("long.wav", 2.5)):
    t = np.arange(int(seconds * 16000)) / 16000
    # a tone that sweeps up, with its amplitude modulated, plus some noise
    samples = 0.3 * np.sin(2 * np.pi * (200 + 300 * t) * t) * np.sin(
        2 * np.pi * 3 * t
    ) + 0.05 * rng.standard_normal(t.shape[0])
    sf.write(name, samples.astype(np.float32), 16000, subtype="PCM_16")
EOF

log "Export it to a .tflite model with two fixed lengths: 1 and 3 seconds"
./export_tflite.py --model-id ./tiny-w2v-bert --lengths 1,3 --output ./tiny.tflite
ls -lh ./tiny.tflite ./tokens.txt

log "Decode with the Python API of LiteRT"
./test_tflite.py --model ./tiny.tflite --tokens ./tokens.txt \
  ./short.wav ./long.wav | tee ./python.txt

log "Decode with sherpa-onnx"
$EXE \
  --provider=litert \
  --litert-accelerator=cpu \
  --w2v-bert-ctc=./tiny.tflite \
  --tokens=./tokens.txt \
  --debug=1 \
  ./short.wav ./long.wav 2>&1 | tee ./sherpa-onnx.txt

log "Compare the transcripts"
python3 - <<'EOF'
import json

# ./short.wav: some text
python = [line.split(": ", 1)[1].strip() for line in open("python.txt")]

# test_tflite.py does not output <unk>, so it is removed here
sherpa_onnx = [
    json.loads(line)["text"].replace("<unk>", "").strip()
    for line in open("sherpa-onnx.txt")
    if line.startswith('{"')
]

print("python:", python)
print("sherpa-onnx:", sherpa_onnx)

assert len(python) == 2, python
assert all(python), python
assert python == sherpa_onnx, (python, sherpa_onnx)
EOF

rm -rf ./tiny-w2v-bert ./tiny.tflite ./tokens.txt ./vocab.json ./short.wav \
  ./long.wav ./python.txt ./sherpa-onnx.txt
