#!/usr/bin/env python3
"""Export a Haas-style blockwise Q4 encoder for Haas-ja-v1.5.

Reference and attribution
-------------------------
The Q4 arithmetic is adapted from ``quantize()`` and ``compress()`` in
Studio Yebisu's ``packing.py`` (Copyright 2026 Studio Yebisu, Apache-2.0):
https://huggingface.co/StudioYebisu-ship-it/Haas-ja-v1.5-Ternary-4bit

The scale-refinement equations and nibble-packing expressions follow that
implementation. The ONNX graph handling, transposition, padding, and conversion
to MatMulNBits initializers are adaptations for sherpa-onnx. This script does
not load the reference project's safetensors checkpoint or implement its
ternary quantization, distillation, or training code.

Input and output
----------------
Run ``python3 ./quantize_int4.py`` from this directory after ``export_onnx.py``.
The input is ``encoder.onnx`` with its adjacent ``encoder.weights`` file.
The outputs are ``encoder.int4.onnx`` and ``encoder.int4.weights``; keep them
together when loading the model. Existing output weights are replaced.
Encoder metadata, including the decoder state layout and mode names, is kept.
The workflow packages this encoder with the existing INT8 decoder and joiner.
This script itself does not quantize or rewrite those two graphs.

Quantization principle
----------------------
For a constant MatMul weight B of shape [K, N], transpose it to [N, K] so
groups follow the input dimension of each output channel, as in PyTorch
Linear weights. Split each row into groups of 64; zero-pad the final group
if necessary. Approximate each floating-point weight w by q * s, where q
is an integer in [-8, 7] and s is a positive scale shared by the group.

Initialize s = max(max(abs(w)), 1e-7) / 7. Repeat three times:

    q = clamp(round(w / s), -8, 7)
    s = max(sum(q * w) / max(sum(q * q), 1), 1e-8)

For fixed codes q, the scale update minimizes the sum of squared weight
reconstruction errors. The guards handle all-zero groups. Keep the codes
from the third round and its updated scale, just as the reference does;
there is no fourth rounding pass. Round the scale to FP16, then store that
rounded value as FP32 to match the floating-point MatMulNBits input type.
This is post-training weight quantization without calibration audio or
retraining. Activations remain floating point.

ONNX Runtime representation
---------------------------
Use MatMulNBitsQuantizer to construct the operator graph and buffer layouts,
then replace its generated weight codes and scales with the Haas Q4 values.
Request the asymmetric layout to obtain explicit zero-point buffers. Store
u = q + 8 in [0, 15] and set every group zero point to 8, so reconstruction
is (u - 8) * s = q * s. Two adjacent codes occupy one byte: the first in
the low nibble and the second in the high nibble. Zero points are also
packed two per byte. The resulting model uses ONNX Runtime's MatMulNBits
operator; it does not need the reference project's Python unpacking code.

Scope and differences from the reference package
-----------------------------------------------
Only constant two-dimensional MatMul weights are selected here. Existing
Conv, Gather, normalization, and other weights are left unchanged; this
script does not rewrite pointwise Conv layers into MatMul. The reference
selects 264 named encoder matrices, including pointwise convolutions, uses
INT8 for selected auxiliary tensors, and stores most remaining tensors as
BF16. Consequently, this ONNX package follows its Q4 arithmetic, but does
not reproduce its complete tensor selection, mixed-precision storage, or
published file size and accuracy. Those need evaluation in GitHub Actions.
"""

from collections import Counter
from pathlib import Path
from typing import Dict

import onnx
import torch
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

BLOCK_SIZE = 64


def quantize_hass_q4(weight: torch.Tensor):
    """Return signed codes and FP16-rounded scales for a [K, N] weight.

    Returns NumPy arrays with shapes [N, ceil(K / 64), 64] (INT8 codes)
    and [N, ceil(K / 64)] (FP32 scales). Padding belongs only to the final
    block; the MatMulNBits node retains the original K dimension.
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected a matrix, got shape {tuple(weight.shape)}")

    # ONNX MatMul stores [K, N]; Haas packs each PyTorch Linear row [N, K].
    rows = weight.t().contiguous().float()
    n_size, k_size = rows.shape
    blocks = (k_size + BLOCK_SIZE - 1) // BLOCK_SIZE
    padded = torch.nn.functional.pad(rows, (0, blocks * BLOCK_SIZE - k_size))
    values = padded.reshape(n_size * blocks, BLOCK_SIZE)

    scale = values.abs().amax(1, keepdim=True).clamp_min(1e-7) / 7
    for _ in range(3):
        codes = (values / scale).round().clamp(-8, 7)
        scale = (
            (codes * values).sum(1, keepdim=True)
            / codes.square().sum(1, keepdim=True).clamp_min(1)
        ).clamp_min(1e-8)

    codes = codes.to(torch.int8).reshape(n_size, blocks, BLOCK_SIZE)
    # Haas stores its scales as FP16. MatMulNBits takes FP32 scales, so restore
    # the same FP16-rounded values to FP32 for the ONNX initializer.
    scales = scale.reshape(n_size, blocks).half().float()
    return codes.cpu().numpy(), scales.cpu().numpy()


def replace_hass_q4_blocks(
    graph: onnx.ModelProto, source_weights: Dict[str, torch.Tensor]
) -> int:
    """Replace MatMulNBits weight buffers in-place and return the node count.

    ``source_weights`` maps original initializer names to [K, N] tensors.
    Match the quantizer's ``<source_name>_Q4`` initializer names to recover
    each source matrix. Nodes without a matching source are skipped.
    """
    initializers = {tensor.name: tensor for tensor in graph.graph.initializer}
    changed = 0
    for node in graph.graph.node:
        if node.op_type != "MatMulNBits" or len(node.input) < 4:
            continue

        packed_name, scale_name, zero_name = node.input[1:4]
        source_name = packed_name.removesuffix("_Q4")
        weight = source_weights.get(source_name)
        if weight is None:
            continue

        codes, scales = quantize_hass_q4(weight)
        packed = onnx.numpy_helper.to_array(initializers[packed_name]).copy()
        packed.fill(0)
        blocks = codes.shape[1]
        values_per_byte = 2
        for n in range(codes.shape[0]):
            for block in range(blocks):
                unsigned = codes[n, block].astype("int16") + 8
                packed[n, block, :] = (
                    unsigned[0::2] | (unsigned[1::2] << 4)
                ).astype(packed.dtype)

        scale_data = onnx.numpy_helper.to_array(initializers[scale_name]).copy()
        if scale_data.shape != scales.shape:
            raise ValueError(
                f"Unexpected scale shape for {source_name}: "
                f"{scale_data.shape} vs {scales.shape}"
            )
        scale_data[...] = scales

        zero_data = onnx.numpy_helper.to_array(initializers[zero_name]).copy()
        zero_point = 8
        for n in range(zero_data.shape[0]):
            for block in range(blocks):
                byte_index = block // values_per_byte
                shift = 4 * (block % values_per_byte)
                old = int(zero_data[n, byte_index])
                zero_data[n, byte_index] = (old & ~(15 << shift)) | (
                    zero_point << shift
                )

        initializers[packed_name].CopyFrom(
            onnx.numpy_helper.from_array(packed, packed_name)
        )
        initializers[scale_name].CopyFrom(
            onnx.numpy_helper.from_array(scale_data, scale_name)
        )
        initializers[zero_name].CopyFrom(
            onnx.numpy_helper.from_array(zero_data, zero_name)
        )
        changed += 1

    return changed


def main():
    source = Path("encoder.onnx")
    destination = Path("encoder.int4.onnx")
    graph = onnx.load(str(source))

    matmul_weight_names = {
        node.input[1]
        for node in graph.graph.node
        if node.op_type == "MatMul" and len(node.input) > 1
    }
    source_weights = {
        tensor.name: torch.from_numpy(onnx.numpy_helper.to_array(tensor))
        for tensor in graph.graph.initializer
        if tensor.name in matmul_weight_names and len(tensor.dims) == 2
    }

    quantizer = MatMulNBitsQuantizer(
        graph,
        bits=4,
        block_size=BLOCK_SIZE,
        is_symmetric=False,
        op_types_to_quantize=("MatMul",),
    )
    quantizer.process()
    graph = quantizer.model.model
    count = replace_hass_q4_blocks(graph, source_weights)
    if count == 0:
        raise RuntimeError("No encoder MatMul weights were converted to Haas Q4")

    props = {item.key: item.value for item in graph.metadata_props}
    props.update(
        {
            "quantization": (
                "Haas Q4 encoder MatMul weights; INT8 decoder and joiner"
            ),
            "quantization_encoder_bits": "4",
            "quantization_block_size": str(BLOCK_SIZE),
        }
    )
    onnx.helper.set_model_props(graph, props)
    graph.doc_string = (
        props.get("modification", "") + "; Haas groupwise Q4 encoder weights"
    )

    weights_name = "encoder.int4.weights"
    Path(weights_name).unlink(missing_ok=True)
    onnx.save_model(
        graph,
        str(destination),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=weights_name,
        size_threshold=1024,
    )
    onnx.checker.check_model(str(destination))

    counts = Counter(node.op_type for node in graph.graph.node)
    print(
        f"{destination}: {destination.stat().st_size / 2**20:.1f} MiB; "
        f"{Path(weights_name).stat().st_size / 2**20:.1f} MiB external weights; "
        f"{count} Haas Q4 MatMul weights, {counts['MatMulNBits']} MatMulNBits nodes",
        flush=True,
    )
    del graph, quantizer


if __name__ == "__main__":
    main()
