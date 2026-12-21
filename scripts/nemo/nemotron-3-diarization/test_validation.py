#!/usr/bin/env python3
#
# Copyright (c)  2026  Xiaomi Corporation
# Copyright (c)  2026  Pingfeng Luo

"""Exercise the Nemotron CLI model contract without downloading weights."""

import os
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import onnx
from onnx import TensorProto, helper

import export_onnx
from compare import run_cli


class TestCliOutput(unittest.TestCase):
    def test_silence_and_invalid_output(self):
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "silence.wav"
            with wave.open(str(audio), "wb") as stream:
                stream.setparams((1, 2, 16000, 16000, "NONE", ""))
                stream.writeframes(bytes(32000))
            with patch("subprocess.check_output", return_value="") as output:
                self.assertEqual(run_cli(Path("cli"), "model", audio, 240), ([], 1.0))
                for line in (
                    "bad output",
                    "0.5 -- 0.4 speaker_00",
                    "0 -- 2 speaker_00",
                ):
                    output.return_value = line
                    with self.subTest(line=line), self.assertRaises(ValueError):
                        run_cli(Path("cli"), "model", audio, 240)


def make_model(*, speakers=8, **metadata):
    """Echo the cache as model output to test dynamic shapes at load and run."""
    tensor = helper.make_tensor_value_info
    inputs = [
        tensor("frontend/preemphasized", TensorProto.FLOAT, [1, "samples"]),
        tensor("chunk_mel_length", TensorProto.INT64, []),
        tensor("context_embeds", TensorProto.FLOAT, [1, "context", 512]),
        tensor("context_length", TensorProto.INT64, []),
    ]
    outputs = [
        tensor("logits", TensorProto.FLOAT, [1, "context", speakers]),
        tensor("embeds", TensorProto.FLOAT, [1, "context", 512]),
        tensor("silence", TensorProto.FLOAT, [512]),
    ]
    nodes = [
        helper.make_node("Gather", ["context_embeds", "slots"], ["logits"], axis=2),
        helper.make_node("Identity", ["context_embeds"], ["embeds"]),
    ]
    constants = [
        helper.make_tensor("slots", TensorProto.INT64, [speakers], range(speakers)),
        helper.make_tensor("silence", TensorProto.FLOAT, [512], [0.0] * 512),
    ]
    graph = helper.make_graph(nodes, "validation", inputs, outputs, constants)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    props = {"model_type": "nemotron_3_diarization", "version": "1"}
    helper.set_model_props(model, {**props, **metadata})
    return model


@unittest.skipUnless(
    os.getenv("SHERPA_ONNX_NEMOTRON_CLI"), "Set SHERPA_ONNX_NEMOTRON_CLI"
)
class TestModelValidation(unittest.TestCase):
    def run_model(self, model, *, samples=1, error=None):
        onnx.checker.check_model(model)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.onnx"
            audio = Path(directory) / "test.wav"
            onnx.save(model, path)
            with wave.open(str(audio), "wb") as stream:
                stream.setparams((1, 2, 16000, samples, "NONE", ""))
                stream.writeframes(bytes(2 * samples))
            result = subprocess.run(
                [
                    os.environ["SHERPA_ONNX_NEMOTRON_CLI"],
                    f"--model={path}",
                    str(audio),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
        if error is None:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertGreater(result.returncode, 0, result.stderr)
            self.assertIn(error, result.stderr)

    def test_metadata(self):
        self.run_model(make_model())
        for key, value, message in [
            ("model_type", "other", "Expected a Nemotron v1"),
            ("version", "2", "Expected a Nemotron v1"),
            ("sample_rate", "8000", "sample_rate"),
            ("hidden_size", "256", "hidden_size"),
            ("preemphasis", "0.5", "preemphasis"),
            ("activity_threshold", "nan", "activity_threshold"),
            ("activity_threshold", "0.5x", "activity_threshold"),
            ("activity_threshold", "0", "activity_threshold"),
            ("activity_threshold", "1", "activity_threshold"),
        ]:
            with self.subTest(key=key, value=value):
                self.run_model(make_model(**{key: value}), error=message)

    def test_inputs(self):
        model = make_model()
        model.graph.input[0].name = "unexpected"
        self.run_model(
            model, error="scripts/nemo/nemotron-3-diarization/export_onnx.py"
        )
        model = make_model()
        model.graph.input[1].type.tensor_type.elem_type = TensorProto.INT32
        self.run_model(model, error="Invalid Nemotron input: chunk_mel_length")
        model = make_model()
        model.graph.input[0].type.tensor_type.shape.dim[1].dim_value = 512
        self.run_model(model, error="Invalid Nemotron input: frontend/preemphasized")

    def test_outputs(self):
        self.run_model(make_model(speakers=7), error="Invalid Nemotron output: logits")
        self.run_model(
            make_model(), samples=160, error="Invalid Nemotron output: logits"
        )

    def test_nonfinite_output(self):
        model = make_model()
        graph = model.graph
        # One encoder row produces eight logit frames for the first 10 ms hop.
        graph.initializer.extend(
            [
                helper.make_tensor("row", TensorProto.FLOAT, [1, 1, 512], [0.0] * 512),
                helper.make_tensor("repeats", TensorProto.INT64, [3], [1, 8, 1]),
                helper.make_tensor("bad", TensorProto.FLOAT, [], [float("nan")]),
            ]
        )
        del graph.node[:]
        graph.node.extend(
            [
                helper.make_node(
                    "Concat", ["context_embeds", "row"], ["embeds"], axis=1
                ),
                helper.make_node("Gather", ["embeds", "slots"], ["scores"], axis=2),
                helper.make_node("Tile", ["scores", "repeats"], ["frames"]),
                helper.make_node("Add", ["frames", "bad"], ["logits"]),
            ]
        )
        self.run_model(model, samples=160, error="Non-finite Nemotron output: logits")


class TestCheckpoint(unittest.TestCase):
    def test_corrupt_weights_preserve_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "model.onnx"
            output.write_bytes(b"previous export")
            (Path(directory) / "model.safetensors").write_bytes(b"incomplete")
            files = {"model.safetensors": export_onnx.FILES["model.safetensors"]}
            args = [
                "export_onnx.py",
                "--checkpoint-dir",
                directory,
                "--output",
                str(output),
            ]
            with patch.object(export_onnx, "FILES", files), patch.object(
                sys, "argv", args
            ):
                with self.assertRaisesRegex(ValueError, "model.safetensors"):
                    export_onnx.main()
            self.assertEqual(output.read_bytes(), b"previous export")


if __name__ == "__main__":
    unittest.main()
