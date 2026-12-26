#!/usr/bin/env python3
# Copyright      2025  Xiaomi Corp.        (authors: Fangjun Kuang)

import argparse
import os
import sys
from pathlib import Path
from typing import Dict

import onnx
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

# Add parent directory to path to import generate_bpe_vocab
sys.path.insert(0, str(Path(__file__).parent.parent))
from torch_jit_compat import restore_torch_jit_script

restore_torch_jit_script(torch)

import nemo.collections.asr as nemo_asr
from generate_bpe_vocab import generate_bpe_vocab_from_model


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--no-external-data",
        dest="external_data",
        action="store_false",
        default=True,
        help="Keep encoder.int8.onnx weights embedded in the graph.",
    )
    return parser.parse_args()


def add_meta_data(
    filename: str, meta_data: Dict[str, str], external_data: bool = True
):
    """Add meta data to an ONNX model. It is changed in-place.

    Args:
      filename:
        Filename of the ONNX model to be changed.
      meta_data:
        Key-value pairs.
      external_data:
        When True, save tensors externally next to the .onnx graph so ONNX
        Runtime can mmap them.
    """
    model = onnx.load(filename)
    while len(model.metadata_props):
        model.metadata_props.pop()

    for key, value in meta_data.items():
        meta = model.metadata_props.add()
        meta.key = key
        meta.value = str(value)

    if external_data:
        weights_name = Path(filename).stem + ".weights"
        Path(filename).with_name(weights_name).unlink(missing_ok=True)
        onnx.save(
            model,
            filename,
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=weights_name,
        )
    else:
        weights_name = Path(filename).stem + ".weights"
        Path(filename).with_name(weights_name).unlink(missing_ok=True)
        onnx.save(model, filename)


def float32_convs(filename: str) -> list[str]:
    """Keep the same encoder convolutions in float32 as Parakeet Ultra."""
    model = onnx.load(filename, load_external_data=False)
    convs = [node.name for node in model.graph.node if node.op_type == "Conv"]

    # A single uint8 scale per tensor loses precision across channels in
    # depthwise convolutions with folded BatchNorm and in the subsampler.
    depthwise = [name for name in convs if "/depthwise_conv/" in name]
    subsampling = [name for name in convs if name.startswith("/pre_encode/")]

    # quantize_dynamic silently ignores unmatched node names.
    if len(depthwise) != 24 or len(subsampling) != 5:
        raise ValueError(
            "Expected 24 depthwise and 5 subsampling convolutions, "
            f"got {len(depthwise)} and {len(subsampling)}"
        )
    return depthwise + subsampling


@torch.no_grad()
def main():
    args = get_args()
    if Path("./parakeet-tdt-0.6b-v3.nemo").is_file():
        asr_model = nemo_asr.models.ASRModel.restore_from(
            restore_path="./parakeet-tdt-0.6b-v3.nemo"
        )
    else:
        asr_model = nemo_asr.models.ASRModel.from_pretrained(
            model_name="nvidia/parakeet-tdt-0.6b-v3"
        )

    asr_model.eval()

    with open("./tokens.txt", "w", encoding="utf-8") as f:
        for i, s in enumerate(asr_model.joint.vocabulary):
            f.write(f"{s} {i}\n")
        f.write(f"<blk> {i+1}\n")
        print("Saved to tokens.txt")

    # Generate bpe.vocab for hotword support
    print("Generating bpe.vocab for hotword support...")
    generate_bpe_vocab_from_model(
        asr_model=asr_model,
        output_path="./bpe.vocab",
    )

    asr_model.encoder.export("encoder.onnx")
    asr_model.decoder.export("decoder.onnx")
    asr_model.joint.export("joiner.onnx")
    os.system("ls -lh *.onnx")

    normalize_type = asr_model.cfg.preprocessor.normalize
    if normalize_type == "NA":
        normalize_type = ""

    meta_data = {
        "vocab_size": asr_model.decoder.vocab_size,
        "normalize_type": normalize_type,
        "pred_rnn_layers": asr_model.decoder.pred_rnn_layers,
        "pred_hidden": asr_model.decoder.pred_hidden,
        "subsampling_factor": 8,
        "model_type": "EncDecRNNTBPEModel",
        "version": "2",
        "model_author": "NeMo",
        "url": "https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3",
        "comment": "Only the transducer branch is exported",
        "feat_dim": 128,
    }

    for m in ["encoder", "decoder", "joiner"]:
        quantize_dynamic(
            model_input=f"./{m}.onnx",
            model_output=f"./{m}.int8.onnx",
            weight_type=QuantType.QUInt8 if m == "encoder" else QuantType.QInt8,
            nodes_to_exclude=float32_convs(f"./{m}.onnx") if m == "encoder" else [],
        )
        os.system("ls -lh *.onnx")

    add_meta_data(
        "encoder.int8.onnx", meta_data, external_data=args.external_data
    )
    add_meta_data("encoder.onnx", meta_data, external_data=True)
    print("meta_data", meta_data)
    Path("ort.config").write_text("SessionConfig.session.disable_prepacking=1\n")


if __name__ == "__main__":
    main()
