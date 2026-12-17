#!/usr/bin/env python3
"""Put large encoder/decoder initializers in one deduplicated data file."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnx


def tensor_bytes(tensor):
    if tensor.HasField("raw_data"):
        return tensor.raw_data
    return np.ascontiguousarray(onnx.numpy_helper.to_array(tensor)).tobytes()


def tensor_key(tensor, data):
    return tensor.data_type, tuple(tensor.dims), len(data), hashlib.sha256(data).digest()


def externalize(model_path, data_path, offsets, first_model):
    model = onnx.load(model_path, load_external_data=False)
    reused_tensors = 0
    reused_bytes = 0
    with data_path.open("wb" if first_model else "ab") as data_file:
        for tensor in model.graph.initializer:
            raw = tensor_bytes(tensor)
            # Keep small shape and axis constants in the graph. This also keeps
            # shape inference straightforward while externalizing learned weights.
            if len(raw) < 4096:
                continue
            key = tensor_key(tensor, raw)
            if key in offsets:
                offset = offsets[key]
                reused_tensors += 1
                reused_bytes += len(raw)
            else:
                offset = data_file.tell()
                data_file.write(raw)
                offsets[key] = offset
            # set_external_data requires the tensor payload to be in raw_data;
            # quantizers may leave it in typed fields such as float_data.
            tensor.raw_data = raw
            onnx.external_data_helper.set_external_data(
                tensor,
                location=data_path.name,
                offset=offset,
                length=len(raw),
            )
            tensor.ClearField("raw_data")
            for field in (
                "float_data", "int32_data", "string_data", "int64_data",
                "double_data", "uint64_data",
            ):
                tensor.ClearField(field)

    onnx.save_model(model, model_path)
    onnx.checker.check_model(str(model_path))
    print(
        f"{model_path}: {model_path.stat().st_size / 2**20:.1f} MiB graph; "
        f"{reused_tensors} tensors reused ({reused_bytes / 2**30:.3f} GiB)",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--data-name", default="shared_weights.data")
    args = parser.parse_args()
    data_path = args.directory / args.data_name
    offsets = {}
    for index, name in enumerate(("encoder.onnx", "decoder.onnx")):
        externalize(args.directory / name, data_path, offsets, index == 0)
    print(
        f"{data_path}: {data_path.stat().st_size / 2**30:.3f} GiB shared weights",
        flush=True,
    )


if __name__ == "__main__":
    main()
