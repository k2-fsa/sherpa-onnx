#!/usr/bin/env python3
"""CI checks for Q4 packing, pointwise conversion, and auxiliary INT8 graphs."""

import unittest

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

from quantize_int4 import BLOCK_SIZE, fingerprint, quantize_rows, rewrite


class TestQuantization(unittest.TestCase):
    def check_operator(self, op, source, attributes=None):
        rng = np.random.default_rng(2026)
        width = 2 * BLOCK_SIZE
        matrix = rng.normal(0, 0.2, (4, width)).astype(np.float32)
        bias = rng.normal(size=4).astype(np.float32)
        attributes = attributes or {}
        if op == "Conv":
            weight = matrix[:, :, None]
            x = rng.normal(size=(2, width, 5)).astype(np.float32)
            shape = [2, 4, 5]
        elif op == "Gather":
            weight = matrix
            x = np.array([[0, 2], [3, 1]], dtype=np.int64)
            shape = [2, 2, width]
        elif op == "Gemm":
            weight = matrix
            x = rng.normal(size=(2, width)).astype(np.float32)
            shape = [2, 4]
        else:
            weight = matrix.T.copy()
            x = rng.normal(size=(2, 5, width)).astype(np.float32)
            shape = [2, 5, 4]

        tensors = [numpy_helper.from_array(weight, "weight")]
        inputs = ["weight", "x"] if op == "Gather" else ["x", "weight"]
        if op in ("Conv", "Gemm"):
            tensors.append(numpy_helper.from_array(bias, "bias"))
            inputs.append("bias")
        graph = helper.make_model(
            helper.make_graph(
                [helper.make_node(op, inputs, ["y"], **attributes)],
                "test",
                [
                    helper.make_tensor_value_info(
                        "x",
                        onnx.TensorProto.INT64
                        if op == "Gather"
                        else onnx.TensorProto.FLOAT,
                        list(x.shape),
                    )
                ],
                [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, shape)],
                tensors,
            ),
            opset_imports=[helper.make_opsetid("", 17)],
            ir_version=9,
        )
        is_q4 = source.startswith("encoder.layers.")
        group = BLOCK_SIZE if is_q4 else width
        codes, scales = quantize_rows(matrix, group, 7 if is_q4 else 127)
        reconstructed = codes.astype(np.float32) * np.repeat(scales, group, axis=1)
        if op == "Gather":
            expected = reconstructed[x]
        elif op == "Conv":
            expected = (x.transpose(0, 2, 1) @ reconstructed.T + bias).transpose(
                0, 2, 1
            )
        else:
            expected = x @ reconstructed.T
            if op == "Gemm":
                expected += bias
        rewrite(graph, {source: fingerprint(matrix)})
        self.assertNotIn("weight", {t.name for t in graph.graph.initializer})
        onnx.checker.check_model(graph)
        session = ort.InferenceSession(
            graph.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        actual = session.run(None, {"x": x})[0]
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)

    def test_q4_matmul(self):
        self.check_operator("MatMul", "encoder.layers.0.self_attn.linear_q.weight")

    def test_q4_pointwise_conv(self):
        self.check_operator("Conv", "encoder.layers.0.conv.pointwise_conv1.weight")

    def test_q4_gemm(self):
        self.check_operator(
            "Gemm", "encoder.layers.0.feed_forward1.linear1.weight", {"transB": 1}
        )

    def test_int8_projection(self):
        self.check_operator("MatMul", "encoder.pre_encode.out.weight")

    def test_int8_joiner(self):
        self.check_operator("Gemm", "joint.joint_net.2.weight", {"transB": 1})

    def test_int8_embedding(self):
        self.check_operator("Gather", "decoder.prediction.embed.weight")

    def test_missing_tensor_fails(self):
        graph = helper.make_model(helper.make_graph([], "empty", [], []))
        with self.assertRaisesRegex(ValueError, "not found"):
            rewrite(graph, {"encoder.layers.0.self_attn.linear_q.weight": "missing"})


if __name__ == "__main__":
    unittest.main()
