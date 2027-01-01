#!/usr/bin/env python3
"""Quantize exported ONNX constant MatMul/Gather weights to blockwise INT4.

Activations and KV caches remain float32 in the graph. Requires an ONNX Runtime build with
MatMulNBits and GatherBlockQuantized CPU kernels (tested with ORT 1.27.0).
This is post-training quantization, not the upstream GGUF QAT checkpoint.
"""

import argparse
from collections import Counter
import logging
from pathlib import Path
import shutil

import onnx
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("onnx"))
    parser.add_argument("--output-dir", type=Path, default=Path("onnx-int4"))
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument(
        "--accuracy-level",
        type=int,
        default=4,
        choices=range(5),
        help="accuracy_level of MatMulNBits. 4 lets ONNX Runtime use its int8 "
        "kernels, which are much faster on CPUs with dot product instructions; "
        "0 leaves it unset",
    )
    parser.add_argument(
        "--keep-embeddings-float",
        action="store_true",
        help="Quantize only MatMul; retain embedding Gather weights in float32",
    )
    args = parser.parse_args()
    if args.model_dir.resolve() == args.output_dir.resolve():
        parser.error("Use a different output directory to preserve the float32 models")
    if args.block_size < 16 or args.block_size & (args.block_size - 1):
        parser.error("--block-size must be a power of two, at least 16")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.getLogger().setLevel(logging.WARNING)
    ops = ("MatMul",) if args.keep_embeddings_float else ("MatMul", "Gather")
    for name in ("encoder.onnx", "decoder.onnx"):
        source, destination = args.model_dir / name, args.output_dir / name
        print(
            f"Quantizing {source} (block size {args.block_size}, {ops})...", flush=True
        )
        graph = onnx.load(source)
        # Gather quantization introduces INT4 tensors and requires opset 21.
        # Convert older operator schemas too; merely changing opset_import
        # would leave legacy ReduceMean axes attributes invalid at opset 21.
        if not args.keep_embeddings_float:
            graph = onnx.version_converter.convert_version(graph, 21)
        quantizer = MatMulNBitsQuantizer(
            graph,
            bits=4,
            block_size=args.block_size,
            is_symmetric=True,
            accuracy_level=args.accuracy_level,
            op_types_to_quantize=ops,
        )
        quantizer.process()
        graph = quantizer.model.model
        props = {p.key: p.value for p in graph.metadata_props}
        props.update(
            {
                "quantization": "INT4 weight-only, float32 activations and KV caches",
                "quantization_block_size": str(args.block_size),
                "quantization_accuracy_level": str(args.accuracy_level),
                "quantization_ops": ",".join(ops),
            }
        )
        props["modification"] = (
            props.get("modification", "") + "; blockwise INT4 weight quantization"
        )
        onnx.helper.set_model_props(graph, props)
        graph.doc_string = props["modification"]
        # Both quantized graphs fit in a single file; no external weights needed.
        quantizer.model.save_model_to_file(
            str(destination), use_external_data_format=False
        )
        onnx.checker.check_model(str(destination))
        counts = Counter(node.op_type for node in graph.graph.node)
        print(
            f"{destination}: {destination.stat().st_size / 2**20:.1f} MiB "
            f"(float32 {source.stat().st_size / 2**20:.1f} MiB); "
            f"{counts['MatMulNBits']} MatMulNBits, "
            f"{counts['GatherBlockQuantized']} GatherBlockQuantized",
            flush=True,
        )
        del graph, quantizer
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
            "\nAdditional modification by sherpa-onnx contributors: post-training "
            f"INT4 weight quantization, block size {args.block_size}, ops {','.join(ops)}; "
            "activations and KV caches remain float32.\n"
        )


if __name__ == "__main__":
    main()
