#!/usr/bin/env python3
# Copyright (c) 2026 Xiaomi Corporation

"""Export the FireRedVAD streaming model with fixed input and cache shapes."""

import argparse
import os
from pathlib import Path

import kaldi_native_io
import numpy as np
import onnx
import torch
import torch.nn as nn
from fireredvad.core.detect_model import DetectModel
from onnxruntime.quantization import QuantType, quantize_dynamic


class StreamingModelWithPackedCache(nn.Module):
    def __init__(self, model, num_caches):
        super().__init__()
        self.model = model
        self.num_caches = num_caches

    def forward(self, feat, caches_in):
        caches = [caches_in[i] for i in range(self.num_caches)]
        probs, caches_out = self.model(feat, caches=caches)
        return probs, torch.stack(caches_out)


def cmvn_metadata(cmvn_path: Path, num_caches, cache_channels, cache_length):
    stats = kaldi_native_io.DoubleMatrix.read(str(cmvn_path)).numpy()
    if stats.shape != (2, 81):
        raise ValueError(f"Expected 80-dimensional CMVN stats, got {stats.shape}")

    count = stats[0, -1]
    if count < 1:
        raise ValueError(f"Invalid CMVN count: {count}")

    means = stats[0, :-1] / count
    variances = stats[1, :-1] / count - means * means
    variances = np.maximum(variances, 1e-20)
    neg_mean = -means.astype(np.float32)
    inv_stddev = (1.0 / np.sqrt(variances)).astype(np.float32)

    return {
        "model_type": "fire-red-vad",
        "version": "1",
        "url": "https://github.com/FireRedTeam/FireRedVAD",
        "maintainer": "https://github.com/k2-fsa/sherpa-onnx",
        "sample_rate": "16000",
        "normalize_samples": "0",
        "frame_length": "400",
        "frame_shift": "160",
        "feat_dim": "80",
        "num_caches": str(num_caches),
        "cache_channels": str(cache_channels),
        "cache_length": str(cache_length),
        "neg_mean": ",".join(format(float(x), ".9g") for x in neg_mean),
        "inv_stddev": ",".join(format(float(x), ".9g") for x in inv_stddev),
    }


def add_metadata(model_path: Path, metadata: dict[str, str]) -> None:
    model_proto = onnx.load(str(model_path))
    while len(model_proto.metadata_props):
        model_proto.metadata_props.pop()
    for key, value in metadata.items():
        item = model_proto.metadata_props.add()
        item.key = key
        item.value = value
    onnx.checker.check_model(model_proto)
    onnx.save(model_proto, str(model_path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Directory containing the FireRedVAD Stream-VAD model",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    task_dir = args.model_dir
    checkpoint = task_dir / "model.pth.tar"
    cmvn_path = task_dir / "cmvn.ark"
    if not checkpoint.is_file() or not cmvn_path.is_file():
        raise FileNotFoundError(
            f"Missing FireRedVAD checkpoint or CMVN under {task_dir}"
        )

    model = DetectModel.from_pretrained(str(task_dir)).eval()
    num_caches = 1 + len(model.dfsmn.fsmns)
    cache_channels = model.dfsmn.fsmn1.lookback_filter.in_channels
    cache_length = model.dfsmn.fsmn1.lookback_padding
    if cache_length <= 0:
        raise ValueError(f"Invalid FireRedVAD cache length: {cache_length}")

    cache_shape = (1, cache_channels, cache_length)
    wrapper = StreamingModelWithPackedCache(model, num_caches).eval()

    feat = torch.zeros(1, 1, 80, dtype=torch.float32)
    caches = torch.zeros(num_caches, *cache_shape, dtype=torch.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (feat, caches),
        str(args.output),
        input_names=["feat", "caches_in"],
        output_names=["probs", "caches_out"],
        opset_version=13,
        do_constant_folding=True,
        dynamo=False,
    )

    metadata = cmvn_metadata(cmvn_path, num_caches, cache_channels, cache_length)
    add_metadata(args.output, metadata)

    int8_output = args.output.with_name(f"{args.output.stem}.int8.onnx")
    quantize_dynamic(
        model_input=str(args.output),
        model_output=str(int8_output),
        weight_type=QuantType.QInt8,
        per_channel=True,
    )
    add_metadata(int8_output, metadata)

    for output in (args.output, int8_output):
        model_proto = onnx.load(str(output))
        print(f"Exported {output} ({os.path.getsize(output):,} bytes)")
        for value in (*model_proto.graph.input, *model_proto.graph.output):
            print(f"{value.name}: {value.type.tensor_type}")


if __name__ == "__main__":
    main()
