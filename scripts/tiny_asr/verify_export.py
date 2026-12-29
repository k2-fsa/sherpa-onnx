#!/usr/bin/env python3
"""Compare the exported TinyASR model with the original PyTorch checkpoint."""

import argparse
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import torch

from export_onnx import RelativePositionBasis, load_model
from test_onnx import (
    OnnxModel,
    compute_features,
    create_fbank,
    greedy_search,
    read_audio,
)


def check_greedy_search():
    # The first blank must skip to frame 2, even though duration 0 wins.
    # Five consecutive zero-length tokens then force a move to frame 3.
    frames = iter([0, 2, 2, 2, 2, 2, 3])

    def join(x, _):
        frame = int(x[0, 0])
        assert frame == next(frames)
        if frame == 0:
            return np.array([[1, 0, 3, 1, 2]])
        if frame == 2:
            return np.array([[0, 1, 3, 1, 2]])
        return np.array([[0, 1, 1, 2, 3]])

    actual = greedy_search(
        np.arange(5)[:, None], 2, 2, lambda y, state: (y, state), join
    )
    assert actual == ([1] * 6, [2] * 5 + [3], [0] * 5 + [2])

    # RNN-T has no duration head. Force three non-blanks on each frame.
    actual = greedy_search(
        np.zeros((2, 1)),
        2,
        2,
        lambda y, state: (y, state),
        lambda x, y: np.array([[0, 1]]),
    )
    assert actual == ([1] * 6, [0] * 3 + [1] * 3, [])


def check_encoder_lengths(model):
    # Include an all-short batch (the convolution needs padding) and a
    # mixed batch, with independent expected lengths at the cutoff.
    for lengths, expected in [
        ([0], [0]),
        ([1, 8], [0, 0]),
        ([15, 16, 8, 17], [0, 2, 0, 3]),
    ]:
        x = np.zeros((len(lengths), max(lengths), 80), dtype=np.float32)
        out, lens = model.run_encoder(x, np.array(lengths, np.int64))
        np.testing.assert_array_equal(lens, expected)
        assert np.isfinite(out).all()


def check_relative_positions():
    # Exercise the old table boundary without allocating a full attention map.
    from zapformer import AngularFreqBasis

    reference = AngularFreqBasis(64)
    basis = RelativePositionBasis(reference.freqs)
    for n in (4, 4096, 4100):
        torch.testing.assert_close(
            basis(n, 0, "cpu"), reference(n, 0, "cpu"), atol=2e-6, rtol=0
        )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--language", required=True)
    parser.add_argument("wavs", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(2)
    encoder, decoder, joiner, tokens = load_model(args.checkpoint, args.language)
    model = OnnxModel("encoder.onnx", "decoder.onnx", "joiner.onnx")
    hidden = decoder.decoder.lstm_hidden
    int8_model = OnnxModel(
        "encoder.int8.onnx",
        "decoder.onnx" if hidden else "decoder.int8.onnx",
        "joiner.int8.onnx",
    )
    context = decoder.decoder.context_size
    num_durations = joiner.num_durations
    for m in (model, int8_model):
        assert m.context_size == context
        assert m.vocab_size == len(tokens)
        meta = m.joiner.get_modelmeta().custom_metadata_map
        assert int(meta["num_durations"]) == num_durations
        assert m.joiner.get_outputs()[0].shape[-1] == len(tokens) + num_durations
        check_encoder_lengths(m)

    assert Path("tokens.txt").read_text(encoding="utf-8").splitlines() == [
        f"{token} {i}" for i, token in enumerate(tokens)
    ]

    check_greedy_search()
    if encoder.architecture == "zapformer":
        check_relative_positions()

    def predict(y, state):
        y = torch.from_numpy(y)
        if state is None:
            return decoder(y), None

        # Use the original recipe's history API as an independent reference.
        state.append(y[0, -1].item())
        out = decoder.decoder(y, need_pad=False, hist=[state]).squeeze(1)
        if decoder.lang is not None:
            out = out + decoder.lang
        return out, state

    for path in args.wavs:
        x = compute_features(read_audio(path), create_fbank())[None]
        lengths = np.array([x.shape[1]], dtype=np.int64)
        ref, ref_lens = encoder(torch.from_numpy(x), torch.from_numpy(lengths))
        out, lens = model.run_encoder(x, lengths)
        np.testing.assert_array_equal(lens, ref_lens.numpy())
        np.testing.assert_allclose(out, ref.numpy(), atol=1e-4, rtol=1e-4)
        expected = greedy_search(
            ref[0, : ref_lens[0]],
            context,
            len(tokens),
            predict,
            lambda a, b: joiner(a, b).numpy(),
            [] if hidden else None,
        )
        actual = model.decode(out, lens)
        assert actual == expected, (path, actual, expected)
        # Quantization may change token choices and timing.
        quantized = int8_model.decode(*int8_model.run_encoder(x, lengths))
        texts = []
        for name, ids in [("FP32", actual[0]), ("INT8", quantized[0])]:
            text = "".join(tokens[i] for i in ids).replace("▁", " ").strip()
            print(path, name, text)
            assert any(
                c.isalpha() for c in text
            ), f"No speech recognized in {path} with {name}"
            texts.append(text)

        # Compare text since quantization can change token boundaries.
        similarity = SequenceMatcher(None, *texts, autojunk=False).ratio()
        assert similarity >= 0.85, f"{path}: FP32/INT8 text similarity {similarity:.1%}"


if __name__ == "__main__":
    main()
