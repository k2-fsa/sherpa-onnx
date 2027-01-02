#!/usr/bin/env bash

set -e

log() {
  # This function is from espnet
  local fname=${BASH_SOURCE[1]##*/}
  echo -e "$(date '+%Y-%m-%d %H:%M:%S') (${fname}:${BASH_LINENO[0]}:${FUNCNAME[1]}) $*"
}

cd scripts/nemo/fast-conformer-hybrid-transducer-ctc

log "Create a tiny randomly initialized NeMo FastConformer CTC model (tiny.nemo),"
log "its ONNX export (tiny.onnx) and two test waves"

# A real checkpoint takes minutes and several GB of RAM to convert, so we
# test with a model that has the same architecture as the FastConformer CTC
# models (dw_striding subsampling by 8, rel_pos attention, per_feature
# normalization) but only a few thousand random weights. Its transcripts are
# meaningless; what we check below is that the exported .tflite model gives
# the same log-probs as NeMo's ONNX export of the same weights, and that
# zero padding to a longer signature does not change them.
#
# The vocabulary is characters and includes a space, so tokens.txt has a
# space token.
python3 - <<'EOF'
import numpy as np
import soundfile as sf
import torch
from nemo.collections.asr.models import EncDecCTCModel
from omegaconf import OmegaConf

labels = [" ", "a", "b", "c", "d", "e", "f", "g"]
cfg = OmegaConf.create(
    {
        "sample_rate": 16000,
        "labels": labels,
        "preprocessor": {
            "_target_": "nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor",
            "sample_rate": 16000,
            "normalize": "per_feature",
            "window_size": 0.025,
            "window_stride": 0.01,
            "window": "hann",
            "features": 80,
            "n_fft": 512,
            "dither": 0.0,
            "pad_to": 0,
        },
        "encoder": {
            "_target_": "nemo.collections.asr.modules.ConformerEncoder",
            "feat_in": 80,
            "n_layers": 2,
            "d_model": 32,
            "subsampling": "dw_striding",
            "subsampling_factor": 8,
            "subsampling_conv_channels": 16,
            "ff_expansion_factor": 2,
            "self_attention_model": "rel_pos",
            "n_heads": 2,
            "conv_kernel_size": 9,
            "xscaling": False,
            "dropout": 0.0,
            "dropout_pre_encoder": 0.0,
            "dropout_emb": 0.0,
            "dropout_att": 0.0,
        },
        "decoder": {
            "_target_": "nemo.collections.asr.modules.ConvASRDecoder",
            "feat_in": 32,
            "num_classes": len(labels),
            "vocabulary": labels,
        },
    }
)

torch.manual_seed(20270102)
model = EncDecCTCModel(cfg=cfg).eval()

with torch.no_grad():
    # With random weights the encoder output hardly changes from frame to
    # frame, so every frame would give the same token. Subtract its mean in
    # the decoder and scale the rest up, so the transcripts are not empty and
    # depend on the input.
    out, _ = model.encoder(
        audio_signal=torch.randn(1, 80, 300), length=torch.tensor([300])
    )
    conv = model.decoder.decoder_layers[0]
    conv.weight *= 50
    conv.bias.copy_(-conv.weight[:, :, 0] @ out[0].mean(dim=-1))

model.save_to("./tiny.nemo")
# The same graph that export-onnx-ctc-non-streaming.py exports
model.export("./tiny.onnx")

rng = np.random.default_rng(20270102)
for name, seconds in (("short.wav", 0.6), ("long.wav", 2.5)):
    t = np.arange(int(seconds * 16000)) / 16000
    # a tone that sweeps up, with its amplitude modulated, plus some noise
    samples = 0.3 * np.sin(2 * np.pi * (200 + 300 * t) * t) * np.sin(
        2 * np.pi * 3 * t
    ) + 0.05 * rng.standard_normal(t.shape[0])
    sf.write(name, samples.astype(np.float32), 16000, subtype="PCM_16")
EOF

log "Export tiny.nemo to a .tflite model with two fixed lengths: 1 and 3 seconds"
./export-tflite-ctc-non-streaming.py \
  --model ./tiny.nemo \
  --lengths 1,3 \
  --output ./tiny.tflite

ls -lh ./tiny.nemo ./tiny.onnx ./tiny.tflite ./tokens.txt
cat ./tokens.txt

log "Check tokens.txt and the signatures of tiny.tflite"
python3 - <<'EOF'
from ai_edge_litert.compiled_model import CompiledModel

# Every line, in order: the labels of tiny.nemo (a space first), then the blank
labels = [" ", "a", "b", "c", "d", "e", "f", "g"]
expected = [f"{t} {i}" for i, t in enumerate(labels)] + [f"<blk> {len(labels)}"]
lines = open("tokens.txt", encoding="utf-8").read().rstrip("\n").split("\n")
assert lines == expected, (lines, expected)

# One signature per --lengths entry: 1 s and 3 s, i.e. 100 and 300 input
# rows. With both, short.wav fits both and --check-padding compares them.
model = CompiledModel.from_file("tiny.tflite")
rows = sorted(
    int(model.get_input_tensor_details(name)["input_features"]["shape"][1])
    for name in model.get_signature_list()
)
assert rows == [100, 300], rows
print("tokens.txt and signatures", rows, "are as expected")
EOF

log "Test the .tflite model on CPU: every signature, and against the .onnx model"
./test-tflite-ctc-non-streaming.py \
  --model ./tiny.tflite \
  --tokens ./tokens.txt \
  --onnx ./tiny.onnx \
  --check-padding \
  ./short.wav ./long.wav

rm -f ./tiny.nemo ./tiny.onnx ./tiny.tflite ./tokens.txt ./short.wav ./long.wav
