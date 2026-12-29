#!/usr/bin/env python3
# Copyright 2026 Studio Yebisu (reference quantization arithmetic)
# SPDX-License-Identifier: Apache-2.0
"""Create a mixed Q4/INT8 Haas-ja-v1.5 ONNX package.

Reference and attribution
-------------------------
The quantization formulas and nibble-packing expressions below are adapted
from quantize() and compress() in Studio Yebisu's packing.py (Apache-2.0):
https://huggingface.co/StudioYebisu-ship-it/Haas-ja-v1.5-Ternary-4bit
The tensor selection follows that project's MAJOR and AUX8 lists. The ONNX
matching and graph rewriting are sherpa-onnx adaptations. This does not load
its trained ternary checkpoint or perform distillation or retraining.

Run after export_onnx.py, in this directory. The inputs are the FP32 encoder,
decoder and joiner ONNX graphs and quantization.json written by the exporter.
Outputs are encoder.int4.onnx + encoder.int4.weights, decoder.mixed.onnx,
and joiner.mixed.onnx. Keep the encoder graph and external data together.
The original FP32 and INT8 files are not modified.

Tensor selection
----------------
Use Q4 for exactly 11 matrices in each of the 24 Conformer encoder layers:
four feed-forward, five attention, and two pointwise-convolution matrices.
Use per-row INT8 for encoder.pre_encode.out.weight,
decoder.prediction.embed.weight, and joint.joint_net.2.weight. Keep the rest
FP32, including activations and recurrent decoder states. Unlike the reference
safetensors package, remaining tensors are not stored as BF16. Consequently,
its published 322.85 MiB size and recognition accuracy do not directly apply.

The exporter records each selected original tensor's shape and SHA-256 digest
of its FP32 row-major matrix. Match ONNX constants by their values, rather than
exporter-generated names, normalizing transposed MatMul and Gemm weights back
to [output, input]. Identity/Transpose aliases are resolved too. All 264 Q4
matrices and all three auxiliary matrices must be found; fail rather than
silently publish a partially quantized model if the export changes.

Quantization principle
----------------------
For each [output, input] Q4 matrix, divide rows into groups of 64 weights.
For INT8, use a whole row per group. Approximate w by q * s. Initialize
s = max(max(abs(w)), 1e-7) / limit, where limit is 7 (Q4) or 127 (INT8).
Repeat three times:

    q = clamp(round(w / s), -limit - 1, limit)
    s = max(sum(q * w) / max(sum(q * q), 1), 1e-8)

The scale update minimizes squared reconstruction error with the codes fixed.
Keep the third round's codes and updated scale, with no fourth rounding pass.
Round scales to FP16 as in the reference, then store these values as FP32 for
ONNX Runtime operators with FP32 inputs. This uses weights only, with no audio
calibration. Require complete Q4 groups as in the reference implementation.

ONNX representation
-------------------
Q4 uses com.microsoft::MatMulNBits with block_size=64 and bits=4. Store
u=q+8 in [0,15], two codes per byte (first in the low nibble), and use the
operator's implicit zero point 8. Thus (u-8)*s equals q*s. A pointwise Conv1d
[N,C,T] becomes Transpose -> MatMulNBits -> Add(bias) -> Transpose; only
ungrouped, unpadded, unit-stride/dilation, kernel-size-one Conv1d is eligible.
If the exporter already lowered a pointwise layer to MatMul, quantize it
without adding transposes. Other convolutions are unchanged.

INT8 linear weights use DequantizeLinear with per-output-channel scales;
computation stays floating point. The embedding gathers INT8 rows and their
scales before casting and multiplying, avoiding a full FP32 embedding tensor
in the serialized graph. Runtime optimizations may cache dequantized weights;
file-size reductions do not imply the same runtime-memory or speed reduction.
Remove unused original constants after rewriting so they do not inflate the
package. Check each saved ONNX graph and print component and total file sizes.
CI then runs test_onnx.py on all test WAVs in both transcription modes.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import helper, numpy_helper

BLOCK_SIZE = 64
MATRICES = (
    "feed_forward1.linear1",
    "feed_forward1.linear2",
    "self_attn.linear_q",
    "self_attn.linear_k",
    "self_attn.linear_v",
    "self_attn.linear_out",
    "self_attn.linear_pos",
    "conv.pointwise_conv1",
    "conv.pointwise_conv2",
    "feed_forward2.linear1",
    "feed_forward2.linear2",
)
MAJOR = {f"encoder.layers.{i}.{m}.weight" for i in range(24) for m in MATRICES}
AUX8 = {
    "encoder.pre_encode.out.weight",
    "decoder.prediction.embed.weight",
    "joint.joint_net.2.weight",
}


def fingerprint(matrix):
    """Identify a canonical [output, input] FP32 matrix without its name."""
    matrix = np.ascontiguousarray(matrix, dtype="<f4")
    return f"{matrix.shape}:{hashlib.sha256(matrix.tobytes()).hexdigest()}"


def write_manifest(model):
    """Record the reference's selected source tensors before ONNX rewriting."""
    state = model.state_dict()
    manifest = {}
    for name in sorted(MAJOR | AUX8):
        value = state[name].detach().float().cpu().numpy()
        if value.ndim == 3 and value.shape[-1] == 1:
            value = value[:, :, 0]
        if value.ndim != 2:
            raise ValueError(f"Expected a matrix for {name}: {value.shape}")
        manifest[name] = fingerprint(value)
    Path("quantization.json").write_text(json.dumps(manifest, indent=2) + "\n")


def quantize_rows(matrix, group, limit):
    """Adapt the reference's three code/scale fitting rounds; return NumPy arrays."""
    rows = torch.from_numpy(np.array(matrix, dtype=np.float32, copy=True))
    if rows.shape[1] % group:
        raise ValueError(f"Shape {tuple(rows.shape)} is not divisible by group {group}")
    values = rows.reshape(-1, group)
    scale = values.abs().amax(1, keepdim=True).clamp_min(1e-7) / limit
    for _ in range(3):
        codes = (values / scale).round().clamp(-limit - 1, limit)
        scale = (
            (codes * values).sum(1, keepdim=True)
            / codes.square().sum(1, keepdim=True).clamp_min(1)
        ).clamp_min(1e-8)
    return (
        codes.to(torch.int8).reshape(rows.shape).numpy(),
        scale.half().float().reshape(rows.shape[0], -1).numpy(),
    )


def rewrite(graph, selected):
    """Quantize selected constants and fail if any reference tensor is missing."""
    constants = {t.name: numpy_helper.to_array(t) for t in graph.graph.initializer}
    for node in graph.graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value":
                    constants[node.output[0]] = numpy_helper.to_array(attr.t)
        elif node.op_type == "Identity" and node.input[0] in constants:
            constants[node.output[0]] = constants[node.input[0]]
        elif node.op_type == "Transpose" and node.input[0] in constants:
            attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            constants[node.output[0]] = constants[node.input[0]].transpose(
                attrs.get("perm")
            )

    by_fingerprint = {}
    for name, digest in selected.items():
        if digest in by_fingerprint:
            raise ValueError(f"Ambiguous source tensor: {name}")
        by_fingerprint[digest] = name
    used = {value for node in graph.graph.node for value in (*node.input, *node.output)}
    used.update(constants)

    def unique(base):
        while base in used:
            base += "_"
        used.add(base)
        return base

    def initializer(base, array):
        name = unique(base)
        graph.graph.initializer.append(
            numpy_helper.from_array(np.ascontiguousarray(array), name)
        )
        return name

    nodes = []
    found = set()
    for node in graph.graph.node:
        if node.op_type not in ("MatMul", "Gemm", "Conv", "Gather"):
            nodes.append(node)
            continue
        index = 0 if node.op_type == "Gather" else 1
        weight = constants.get(node.input[index])
        if weight is None:
            nodes.append(node)
            continue
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        if node.op_type == "MatMul":
            matrix = weight.T if weight.ndim == 2 else None
        elif node.op_type == "Gemm":
            matrix = weight if attrs.get("transB", 0) else weight.T
        elif node.op_type == "Conv":
            matrix = (
                weight[:, :, 0] if weight.ndim == 3 and weight.shape[-1] == 1 else None
            )
        else:
            matrix = weight
        if matrix is None or matrix.ndim != 2:
            nodes.append(node)
            continue
        source = by_fingerprint.get(fingerprint(matrix))
        if source is None:
            nodes.append(node)
            continue
        found.add(source)
        prefix = unique(source + "_quantized")

        if source in AUX8:
            codes, scales = quantize_rows(matrix, matrix.shape[1], 127)
            if node.op_type == "Gather":
                if attrs.get("axis", 0) != 0:
                    raise ValueError(f"Unsupported embedding axis: {source}")
                code_name = initializer(prefix + "_codes", codes)
                scale_name = initializer(prefix + "_scales", scales)
                rows, row_scales, floats = (
                    unique(prefix + x) for x in ("_rows", "_row_scales", "_float")
                )
                nodes.extend(
                    [
                        helper.make_node(
                            "Gather", [code_name, node.input[1]], [rows], axis=0
                        ),
                        helper.make_node(
                            "Gather", [scale_name, node.input[1]], [row_scales], axis=0
                        ),
                        helper.make_node(
                            "Cast", [rows], [floats], to=onnx.TensorProto.FLOAT
                        ),
                        helper.make_node(
                            "Mul", [floats, row_scales], list(node.output)
                        ),
                    ]
                )
            elif node.op_type in ("MatMul", "Gemm"):
                transposed = node.op_type == "MatMul" or not attrs.get("transB", 0)
                code_name = initializer(
                    prefix + "_codes", codes.T if transposed else codes
                )
                scale_shape = (1, -1) if transposed else (-1, 1)
                scale_name = initializer(
                    prefix + "_scales", scales[:, 0].reshape(scale_shape)
                )
                floats = unique(prefix + "_float")
                dequantized = unique(prefix + "_dequantized")
                nodes.extend(
                    [
                        helper.make_node(
                            "Cast", [code_name], [floats], to=onnx.TensorProto.FLOAT
                        ),
                        helper.make_node("Mul", [floats, scale_name], [dequantized]),
                    ]
                )
                node.input[1] = dequantized
                nodes.append(node)
            else:
                raise ValueError(
                    f"Unexpected auxiliary operator {node.op_type}: {source}"
                )
            continue

        if node.op_type not in ("MatMul", "Gemm", "Conv"):
            raise ValueError(f"Unexpected Q4 operator {node.op_type}: {source}")
        x = node.input[0]
        if node.op_type == "Conv":
            if (
                attrs.get("group", 1) != 1
                or attrs.get("strides", [1]) != [1]
                or attrs.get("pads", [0, 0]) != [0, 0]
                or attrs.get("dilations", [1]) != [1]
                or attrs.get("auto_pad", b"NOTSET") != b"NOTSET"
            ):
                raise ValueError(f"Unsupported pointwise convolution: {source}")
            x = unique(prefix + "_input")
            nodes.append(
                helper.make_node("Transpose", [node.input[0]], [x], perm=[0, 2, 1])
            )
        elif node.op_type == "Gemm":
            if attrs.get("alpha", 1.0) != 1 or attrs.get("beta", 1.0) != 1:
                raise ValueError(f"Unsupported Gemm scale: {source}")
            if attrs.get("transA", 0):
                x = unique(prefix + "_input")
                nodes.append(
                    helper.make_node("Transpose", [node.input[0]], [x], perm=[1, 0])
                )

        codes, scales = quantize_rows(matrix, BLOCK_SIZE, 7)
        n_size, k_size = matrix.shape
        unsigned = codes.astype(np.int16).reshape(n_size, -1, BLOCK_SIZE) + 8
        packed = (unsigned[:, :, ::2] | (unsigned[:, :, 1::2] << 4)).astype(np.uint8)
        code_name = initializer(prefix + "_codes", packed)
        scale_name = initializer(prefix + "_scales", scales)
        y = unique(prefix + "_output")
        nodes.append(
            helper.make_node(
                "MatMulNBits",
                [x, code_name, scale_name],
                [y],
                domain="com.microsoft",
                K=k_size,
                N=n_size,
                bits=4,
                block_size=BLOCK_SIZE,
            )
        )
        if node.op_type in ("Conv", "Gemm") and len(node.input) > 2 and node.input[2]:
            biased = unique(prefix + "_bias")
            nodes.append(helper.make_node("Add", [y, node.input[2]], [biased]))
            y = biased
        if node.op_type == "Conv":
            nodes.append(
                helper.make_node("Transpose", [y], list(node.output), perm=[0, 2, 1])
            )
        else:
            nodes[-1].output[0] = node.output[0]

    missing = set(selected) - found
    if missing:
        raise ValueError(f"Selected weights not found in ONNX graph: {sorted(missing)}")
    # Backward liveness drops dead original weights and their aliases.
    live = {output.name for output in graph.graph.output}
    retained = []
    for node in reversed(nodes):
        if live.intersection(node.output):
            retained.append(node)
            live.update(node.input)
    del graph.graph.node[:]
    graph.graph.node.extend(reversed(retained))
    tensors = [tensor for tensor in graph.graph.initializer if tensor.name in live]
    del graph.graph.initializer[:]
    graph.graph.initializer.extend(tensors)
    if any(name in MAJOR for name in found):
        if not any(op.domain == "com.microsoft" for op in graph.opset_import):
            graph.opset_import.append(helper.make_opsetid("com.microsoft", 1))
    print(f"Converted {len(found & MAJOR)} Q4 and {len(found & AUX8)} INT8 tensors")


def main():
    manifest = json.loads(Path("quantization.json").read_text())
    if set(manifest) != MAJOR | AUX8:
        raise ValueError("Expected all 264 Q4 and three INT8 source tensors")
    total = 0
    for part, prefix in (
        ("encoder", "encoder."),
        ("decoder", "decoder."),
        ("joiner", "joint."),
    ):
        graph = onnx.load(f"{part}.onnx")
        selected = {
            name: digest for name, digest in manifest.items() if name.startswith(prefix)
        }
        rewrite(graph, selected)
        props = {item.key: item.value for item in graph.metadata_props}
        props[
            "quantization"
        ] = "Haas Q4 encoder matrices; three per-row INT8 auxiliary matrices; other weights FP32"
        props[
            "quantization_reference"
        ] = "https://huggingface.co/StudioYebisu-ship-it/Haas-ja-v1.5-Ternary-4bit"
        helper.set_model_props(graph, props)
        destination = Path(
            "encoder.int4.onnx" if part == "encoder" else f"{part}.mixed.onnx"
        )
        files = [destination]
        if part == "encoder":
            weights = Path("encoder.int4.weights")
            weights.unlink(missing_ok=True)
            onnx.save_model(
                graph,
                str(destination),
                save_as_external_data=True,
                all_tensors_to_one_file=True,
                location=weights.name,
            )
            files.append(weights)
        else:
            onnx.save_model(graph, str(destination))
        onnx.checker.check_model(str(destination))
        for path in files:
            size = path.stat().st_size
            total += size
            print(f"{path}: {size} bytes ({size / 2**20:.2f} MiB)", flush=True)
        del graph
    print(f"Total mixed ONNX model size: {total} bytes ({total / 2**20:.2f} MiB)")


if __name__ == "__main__":
    main()
