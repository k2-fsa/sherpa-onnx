#!/usr/bin/env python3
"""Compare full-context ONNX and PyTorch TinyASR on 16 kHz speech."""

import argparse
from pathlib import Path

import kaldi_native_fbank as knf
import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch

from export_onnx import RelativePositionBasis, load_model
from zapformer import AngularFreqBasis


def features(path):
    audio, rate = sf.read(path, dtype="float32")
    assert rate == 16000 and audio.ndim == 1, (rate, audio.shape)
    opts = knf.FbankOptions()
    opts.frame_opts.dither = 0
    opts.frame_opts.snip_edges = False
    opts.mel_opts.num_bins = 80
    opts.mel_opts.high_freq = -400
    fbank = knf.OnlineFbank(opts)
    fbank.accept_waveform(rate, audio.tolist())
    fbank.input_finished()
    return np.stack([fbank.get_frame(i) for i in range(fbank.num_frames_ready)])


def greedy_search(encoded, context, vocab_size, predict, join):
    # TinyASR starts with an all-blank context. A blank must advance time.
    ids = [0] * context
    frames = []
    steps = []
    t = repeats = 0
    pred = predict(np.array([ids], dtype=np.int64))
    while t < len(encoded):
        logits = join(encoded[t : t + 1], pred)[0]
        token = int(logits[:vocab_size].argmax())
        durations = logits[vocab_size:]
        if token == 0:
            step = 1 + int(durations[1:].argmax())
        else:
            step = int(durations.argmax())
            ids.append(token)
            frames.append(t)
            steps.append(step)
            pred = predict(np.array([ids[-context:]], dtype=np.int64))
        repeats = repeats + 1 if step == 0 else 0
        if repeats == 5:
            step, repeats = 1, 0
        t += step
    return ids[context:], frames, steps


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

    actual = greedy_search(np.arange(5)[:, None], 2, 2, lambda y: y, join)
    assert actual == ([1] * 6, [2] * 5 + [3], [0] * 5 + [2])


def check_encoder_lengths(enc):
    # Include an all-short batch (the convolution needs padding) and a
    # mixed batch, with independent expected lengths at the cutoff.
    for lengths, expected in [([1, 8], [0, 0]), ([15, 16, 8, 17], [0, 2, 0, 3])]:
        x = np.zeros((len(lengths), max(lengths), 80), dtype=np.float32)
        out, lens = enc.run(None, {"x": x, "x_lens": np.array(lengths, np.int64)})
        np.testing.assert_array_equal(lens, expected)
        assert np.isfinite(out).all()


def check_relative_positions():
    # Exercise the old table boundary without allocating a full attention map.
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
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    enc, dec, joint = [
        ort.InferenceSession(name + ".onnx", opts, providers=["CPUExecutionProvider"])
        for name in ("encoder", "decoder", "joiner")
    ]
    # The C++ runtime reads the vocabulary from the decoder and the duration
    # count from the joiner. Check the packaged files, too.
    context = decoder.decoder.context_size
    meta = dec.get_modelmeta().custom_metadata_map
    assert int(meta["context_size"]) == context
    assert int(meta["vocab_size"]) == len(tokens)
    num_durations = int(joint.get_modelmeta().custom_metadata_map["num_durations"])
    assert num_durations == joiner.joiner.duration_linear.out_features
    assert joint.get_outputs()[0].shape[-1] == len(tokens) + num_durations
    assert Path("tokens.txt").read_text(encoding="utf-8").splitlines() == [
        f"{token} {i}" for i, token in enumerate(tokens)
    ]

    check_greedy_search()
    check_encoder_lengths(enc)
    check_relative_positions()

    for path in args.wavs:
        x = features(path)[None]
        lengths = np.array([x.shape[1]], dtype=np.int64)
        ref, ref_lens = encoder(torch.from_numpy(x), torch.from_numpy(lengths))
        out, lens = enc.run(None, {"x": x, "x_lens": lengths})
        np.testing.assert_array_equal(lens, ref_lens.numpy())
        np.testing.assert_allclose(out, ref.numpy(), atol=1e-4, rtol=1e-4)
        expected = greedy_search(
            ref[0, : ref_lens[0]],
            context,
            len(tokens),
            lambda y: decoder(torch.from_numpy(y)),
            lambda a, b: joiner(a, b).numpy(),
        )
        actual = greedy_search(
            out[0, : lens[0]],
            context,
            len(tokens),
            lambda y: dec.run(None, {"y": y})[0],
            lambda a, b: joint.run(None, {"encoder_out": a, "decoder_out": b})[0],
        )
        assert actual == expected, (path, actual, expected)
        text = "".join(tokens[i] for i in actual[0]).replace("▁", " ").strip()
        print(path, text)
        assert text, f"No speech recognized in {path}"


if __name__ == "__main__":
    main()
