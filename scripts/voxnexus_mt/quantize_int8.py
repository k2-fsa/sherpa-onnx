#!/usr/bin/env python3
"""INT8 ONNX export with unchanged graph I/O and float32 KV caches.

Default MatMul uses ORT dynamic INT8 activation quantization and INT8 weights.
Optional --method weight-only uses MatMulNBits (bits=8), slower on the test Mac.
Embeddings use per-row symmetric INT8
weights: gather integer rows/scales, then cast and rescale just the chosen rows.
No full floating-point embedding matrix is materialized by this graph.
"""

import argparse
from collections import Counter
import logging
from pathlib import Path
import shutil

import numpy as np
import onnx
from onnx import numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer


def quantize_embeddings(graph):
    weights = {t.name: t for t in graph.graph.initializer}
    nodes, count = [], 0
    for node in graph.graph.node:
        if node.op_type != "Gather" or node.input[0] not in weights:
            nodes.append(node)
            continue
        weight = weights[node.input[0]]
        axis = next((a.i for a in node.attribute if a.name == "axis"), 0)
        if (
            weight.data_type != onnx.TensorProto.FLOAT
            or len(weight.dims) != 2
            or axis != 0
        ):
            nodes.append(node)
            continue
        matrix = numpy_helper.to_array(weight)
        scales = np.maximum(
            np.max(np.abs(matrix), axis=1) / 127.0, np.finfo(np.float32).tiny
        )
        quantized = np.clip(np.rint(matrix / scales[:, None]), -127, 127).astype(
            np.int8
        )
        prefix = node.name + "_int8"
        for name, value in [
            (prefix + "_weight", quantized),
            (prefix + "_scales", scales),
            (prefix + "_axes", np.array([-1], np.int64)),
        ]:
            graph.graph.initializer.append(numpy_helper.from_array(value, name))
        nodes.extend(
            [
                onnx.helper.make_node(
                    "Gather",
                    [prefix + "_weight", node.input[1]],
                    [prefix + "_rows"],
                    name=prefix + "_gather",
                    axis=0,
                ),
                onnx.helper.make_node(
                    "Gather",
                    [prefix + "_scales", node.input[1]],
                    [prefix + "_row_scales"],
                    name=prefix + "_gather_scales",
                    axis=0,
                ),
                onnx.helper.make_node(
                    "Unsqueeze",
                    [prefix + "_row_scales", prefix + "_axes"],
                    [prefix + "_broadcast_scales"],
                    name=prefix + "_unsqueeze",
                ),
                onnx.helper.make_node(
                    "Cast",
                    [prefix + "_rows"],
                    [prefix + "_float_rows"],
                    name=prefix + "_cast",
                    to=onnx.TensorProto.FLOAT,
                ),
                onnx.helper.make_node(
                    "Mul",
                    [prefix + "_float_rows", prefix + "_broadcast_scales"],
                    list(node.output),
                    name=prefix + "_rescale",
                ),
            ]
        )
        count += 1
    del graph.graph.node[:]
    graph.graph.node.extend(nodes)
    used = {name for n in graph.graph.node for name in n.input}
    retained = [t for t in graph.graph.initializer if t.name in used]
    del graph.graph.initializer[:]
    graph.graph.initializer.extend(retained)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("onnx"))
    parser.add_argument("--output-dir", type=Path, default=Path("onnx-int8"))
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument(
        "--method", choices=("dynamic", "weight-only"), default="dynamic"
    )
    args = parser.parse_args()
    if args.model_dir.resolve() == args.output_dir.resolve():
        parser.error("Source and output directories must differ")
    if args.block_size < 16 or args.block_size & (args.block_size - 1):
        parser.error("--block-size must be a power of two, at least 16")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.getLogger().setLevel(logging.WARNING)
    for name in ("encoder.onnx", "decoder.onnx"):
        print(f"Quantizing {name}...", flush=True)
        graph = onnx.load(args.model_dir / name)
        embeddings = quantize_embeddings(graph)
        output = args.output_dir / name
        if args.method == "dynamic":
            quantize_dynamic(
                graph,
                output,
                op_types_to_quantize=["MatMul"],
                per_channel=True,
                weight_type=QuantType.QInt8,
                extra_options={"MatMulConstBOnly": True},
            )
            del graph
            graph = onnx.load(output)
        else:
            quantizer = MatMulNBitsQuantizer(
                graph,
                bits=8,
                block_size=args.block_size,
                is_symmetric=True,
                op_types_to_quantize=("MatMul",),
            )
            quantizer.process()
            graph = quantizer.model.model
        props = {p.key: p.value for p in graph.metadata_props}
        props.update(
            {
                "quantization": f"INT8 {args.method}; unchanged graph I/O, float32 KV caches",
                "quantization_block_size": str(args.block_size)
                if args.method == "weight-only"
                else "not applicable (per-channel)",
                "embedding_quantization": "per-row symmetric int8, gather then rescale",
            }
        )
        props["modification"] = (
            props.get("modification", "") + "; INT8 weight quantization"
        )
        onnx.helper.set_model_props(graph, props)
        graph.doc_string = props["modification"]
        onnx.save(graph, output)
        onnx.checker.check_model(str(output))
        counts = Counter(n.op_type for n in graph.graph.node)
        print(
            f"{output}: {output.stat().st_size / 2**20:.1f} MiB; "
            f"{counts['MatMulNBits'] + counts['MatMulInteger']} INT8 MatMul weights, {embeddings} INT8 embedding",
            flush=True,
        )
        del graph
        if args.method == "weight-only":
            del quantizer
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "LICENSE",
        "GEMMA_TERMS",
        "NOTICE",
    ):
        shutil.copyfile(args.model_dir / name, args.output_dir / name)
    with (args.output_dir / "NOTICE").open("a") as f:
        f.write(
            f"\nAdditional modification by sherpa-onnx contributors: INT8 {args.method} "
            "quantization, per-row INT8 embeddings; graph interfaces unchanged, KV caches float32.\n"
        )


if __name__ == "__main__":
    main()
