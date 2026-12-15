#!/usr/bin/env python3
# Copyright    2026  Bill Sun

"""
Add meta data to the ZIPA small CTC models from
https://huggingface.co/anyspeech/zipa-small-crctc-500k

ZIPA (https://github.com/lingjzhu/zipa) is a phone recognizer. It is a
Zipformer CTC model whose 127 tokens are IPA symbols, trained on speech in
many languages. It runs with --zipformer-ctc-model.

NodeArg(name='x', type='tensor(float)', shape=['N', 'T', 80])
NodeArg(name='x_lens', type='tensor(int64)', shape=['N'])
-----
NodeArg(name='log_probs', type='tensor(float)', shape=['N', 'T', 127])
NodeArg(name='log_probs_len', type='tensor(int64)', shape=['N'])

Its output frames are 20 ms long, not 40 ms as in the Zipformer CTC models
from icefall, so subsampling_factor is set to 2. Without it, the timestamps
are twice the true time.

The models already have model_type, version, model_author and comment.
They are kept. This script also checks that the outputs do not change.
"""

import numpy as np
import onnx
import onnxruntime as ort

MODELS = ["./model.onnx", "./model.int8.onnx"]

META_DATA = {
    "subsampling_factor": 2,
    "url": "https://github.com/lingjzhu/zipa",
    "see_also": "https://huggingface.co/anyspeech/zipa-small-crctc-500k",
    "license": "CC-BY-4.0",
    "language": "multilingual (IPA phones)",
}


def run(filename: str, x: np.ndarray) -> np.ndarray:
    session_opts = ort.SessionOptions()
    session_opts.inter_op_num_threads = 1
    session_opts.intra_op_num_threads = 1
    session_opts.log_severity_level = 3

    sess = ort.InferenceSession(
        filename, sess_options=session_opts, providers=["CPUExecutionProvider"]
    )
    x_lens = np.array([x.shape[1]], dtype=np.int64)
    return sess.run(["log_probs"], {"x": x, "x_lens": x_lens})[0]


def add_meta_data(filename: str):
    model = onnx.load(filename)

    meta_data = {p.key: p.value for p in model.metadata_props}
    meta_data.update({k: str(v) for k, v in META_DATA.items()})

    while len(model.metadata_props):
        model.metadata_props.pop()

    for key, value in meta_data.items():
        meta = model.metadata_props.add()
        meta.key = key
        meta.value = value

    print("--------------------")
    print(filename)
    print(model.metadata_props)

    onnx.save(model, filename)


def main():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1, 200, 80)).astype(np.float32)
    for filename in MODELS:
        before = run(filename, x)
        add_meta_data(filename)
        after = run(filename, x)
        assert np.array_equal(before, after), filename


if __name__ == "__main__":
    main()
