#!/usr/bin/env python3
# Copyright (c) 2026 zayan

"""Check that a complete last chunk is decoded, with small deterministic ONNX models."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import _sherpa_onnx as sherpa_onnx
except ImportError:
    from sherpa_onnx.lib import _sherpa_onnx as sherpa_onnx

try:
    import onnx
    from onnx import TensorProto as T
    from onnx import helper as h
    from onnx import numpy_helper as nh
except ImportError:
    onnx = None

SAMPLE_RATE = 16000
FRAME_SHIFT = SAMPLE_RATE // 100
CHUNK_SIZE = 25
CHUNK_SHIFT = 16
FEATURE_DIM = 80
VOCAB_SIZE = 2  # including the blank

METADATA = dict(
    vocab_size=VOCAB_SIZE - 1,  # NeMo does not count the blank
    window_size=CHUNK_SIZE,
    chunk_shift=CHUNK_SHIFT,
    subsampling_factor=8,
    normalize_type="",
    feat_dim=FEATURE_DIM,
    pred_rnn_layers=1,
    pred_hidden=1,
    cache_last_channel_dim1=1,
    cache_last_channel_dim2=1,
    cache_last_channel_dim3=1,
    cache_last_time_dim1=1,
    cache_last_time_dim2=1,
    cache_last_time_dim3=1,
)


def tensor(name, value):
    return nh.from_array(np.asarray(value), name=name)


def save_graph(path, nodes, inputs, outputs, initializers=(), metadata=None):
    model = h.make_model(
        h.make_graph(nodes, path.stem, inputs, outputs, initializers),
        opset_imports=[h.make_opsetid("", 17)],
        ir_version=8,
    )
    for key, value in (metadata or {}).items():
        model.metadata_props.add(key=key, value=str(value))
    onnx.checker.check_model(model)
    onnx.save(model, path)


def save_encoder(path, output):
    """Save a cache-aware streaming model, which returns `output` for every chunk."""
    states = [
        ("cache_last_channel", T.FLOAT, [1, 1, 1, 1]),
        ("cache_last_time", T.FLOAT, [1, 1, 1, 1]),
        ("cache_last_channel_len", T.INT64, [1]),
    ]
    # A fixed input shape. A chunk of any other size is an error.
    inputs = [
        h.make_tensor_value_info("audio", T.FLOAT, [1, FEATURE_DIM, CHUNK_SIZE]),
        h.make_tensor_value_info("length", T.INT64, [1]),
    ] + [h.make_tensor_value_info(*s) for s in states]
    outputs = [
        h.make_tensor_value_info("output", T.FLOAT, output.shape),
        h.make_tensor_value_info("output_length", T.INT64, [1]),
    ] + [h.make_tensor_value_info(f"{n}_next", t, s) for n, t, s in states]

    nodes = [
        h.make_node("Constant", [], ["output"], value=tensor("output", output)),
        h.make_node("Identity", ["length"], ["output_length"]),
    ] + [h.make_node("Identity", [n], [f"{n}_next"]) for n, _, _ in states]
    save_graph(path, nodes, inputs, outputs, metadata=METADATA)


def save_tokens(directory):
    (directory / "tokens.txt").write_text("a 0\n<blk> 1\n", encoding="utf-8")


def create_ctc_config(directory):
    save_encoder(directory / "model.onnx", np.zeros((1, 2, VOCAB_SIZE), np.float32))
    return sherpa_onnx.OnlineModelConfig(
        nemo_ctc=sherpa_onnx.OnlineNeMoCtcModelConfig(str(directory / "model.onnx")),
        tokens=str(directory / "tokens.txt"),
        num_threads=1,
    )


def create_transducer_config(directory):
    save_encoder(directory / "encoder.onnx", np.zeros((1, 1, 2), np.float32))
    save_graph(
        directory / "decoder.onnx",
        [
            h.make_node("Cast", ["targets"], ["value"], to=T.FLOAT),
            h.make_node("Reshape", ["value", "shape"], ["decoded"]),
            h.make_node("Identity", ["length"], ["length_next"]),
            h.make_node("Identity", ["h"], ["h_next"]),
            h.make_node("Identity", ["c"], ["c_next"]),
        ],
        [
            h.make_tensor_value_info("targets", T.INT32, [1, 1]),
            h.make_tensor_value_info("length", T.INT32, [1]),
            h.make_tensor_value_info("h", T.FLOAT, [1, 1, 1]),
            h.make_tensor_value_info("c", T.FLOAT, [1, 1, 1]),
        ],
        [
            h.make_tensor_value_info("decoded", T.FLOAT, [1, 1, 1]),
            h.make_tensor_value_info("length_next", T.INT32, [1]),
            h.make_tensor_value_info("h_next", T.FLOAT, [1, 1, 1]),
            h.make_tensor_value_info("c_next", T.FLOAT, [1, 1, 1]),
        ],
        [tensor("shape", np.array([1, 1, 1], np.int64))],
    )
    # Always return blank.
    save_graph(
        directory / "joiner.onnx",
        [
            h.make_node("Add", ["encoded", "decoded"], ["sum"]),
            h.make_node("Mul", ["sum", "zero"], ["zeros"]),
            h.make_node("Add", ["zeros", "scores"], ["logits"]),
        ],
        [
            h.make_tensor_value_info("encoded", T.FLOAT, [1, 1, 1]),
            h.make_tensor_value_info("decoded", T.FLOAT, [1, 1, 1]),
        ],
        [h.make_tensor_value_info("logits", T.FLOAT, [1, VOCAB_SIZE, 1])],
        [
            tensor("zero", np.array(0, np.float32)),
            tensor("scores", np.array([[[0], [1]]], np.float32)),
        ],
    )
    return sherpa_onnx.OnlineModelConfig(
        transducer=sherpa_onnx.OnlineTransducerModelConfig(
            encoder=str(directory / "encoder.onnx"),
            decoder=str(directory / "decoder.onnx"),
            joiner=str(directory / "joiner.onnx"),
        ),
        tokens=str(directory / "tokens.txt"),
        num_threads=1,
    )


@unittest.skipIf(onnx is None, "onnx is needed to generate the test models")
class TestOnlineRecognizerLastChunk(unittest.TestCase):
    def test_last_chunk_is_decoded(self):
        for create_config in (create_ctc_config, create_transducer_config):
            with self.subTest(
                create_config.__name__
            ), tempfile.TemporaryDirectory() as d:
                directory = Path(d)
                save_tokens(directory)
                recognizer = sherpa_onnx.OnlineRecognizer(
                    sherpa_onnx.OnlineRecognizerConfig(
                        feat_config=sherpa_onnx.FeatureExtractorConfig(),
                        model_config=create_config(directory),
                        enable_endpoint=False,
                        decoding_method="greedy_search",
                    )
                )

                for num_chunks in (1, 2, 5):
                    num_frames = CHUNK_SIZE + (num_chunks - 1) * CHUNK_SHIFT
                    for offset, expected in (
                        (-1, num_chunks - 1),
                        (0, num_chunks),
                        (1, num_chunks),
                    ):
                        self.assertEqual(
                            self.count_chunks(recognizer, num_frames + offset),
                            expected,
                            f"{num_frames + offset} frames",
                        )

    def count_chunks(self, recognizer, num_frames):
        stream = recognizer.create_stream()
        samples = np.zeros(num_frames * FRAME_SHIFT, np.float32)
        stream.accept_waveform(SAMPLE_RATE, samples)
        stream.input_finished()

        num_chunks = 0
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
            num_chunks += 1
        return num_chunks


if __name__ == "__main__":
    unittest.main()
