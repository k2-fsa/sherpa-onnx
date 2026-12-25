#!/usr/bin/env python3
# Copyright (c)  2026  graehl

"""
Decode waves with a w2v-BERT CTC LiteRT (.tflite) model exported by
export_tflite.py, using ai_edge_litert on the CPU.

Usage:

    ./test_tflite.py --model ./model.tflite --tokens ./tokens.txt \\
        ./0.wav ./1.wav
"""

import argparse

import numpy as np
import soundfile as sf
from ai_edge_litert.compiled_model import CompiledModel, HardwareAccelerator

from test_onnx import compute_features, greedy, load_tokens, to_text


def get_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--model", type=str, required=True, help="model.tflite")
    parser.add_argument("--tokens", type=str, required=True, help="tokens.txt")
    parser.add_argument("waves", nargs="+", help="16 kHz mono waves")
    return parser.parse_args()


def find_blank_id(id2token) -> int:
    for i, t in id2token.items():
        if t == "<blk>":
            return i
    raise ValueError("tokens.txt has no <blk> entry")


def main():
    args = get_args()
    id2token = load_tokens(args.tokens)
    blank_id = find_blank_id(id2token)

    compiled = CompiledModel.from_file(
        args.model, hardware_accel=HardwareAccelerator.CPU
    )

    sigs = []
    for name in compiled.get_signature_list():
        details = compiled.get_input_tensor_details(name)
        positions = int(details["input_features"]["shape"][1])
        sigs.append((positions, name))
    sigs.sort()

    for w in args.waves:
        samples, sample_rate = sf.read(w, dtype="float32", always_2d=True)
        assert sample_rate == 16000, (w, sample_rate)
        # One input row is two 25 ms frames, 10 ms apart: 560 samples.
        if samples.shape[0] < 560:
            print(f"{w}: skipped, shorter than one input row (35 ms)")
            continue
        x = compute_features(samples[:, 0], sample_rate)
        rows = x.shape[0]
        match = next(((p, n) for p, n in sigs if p >= rows), None)
        if match is None:
            raise SystemExit(
                f"{w}: {rows} rows exceeds longest signature ({sigs[-1][0]})"
            )
        positions, sig_name = match
        padded = np.zeros((1, positions, 160), dtype=np.float32)
        padded[0, :rows] = x

        in_bufs = {
            name: compiled.create_input_buffer_by_name(sig_name, name)
            for name in ("input_features", "input_lengths")
        }
        out_bufs = {
            name: compiled.create_output_buffer_by_name(sig_name, name)
            for name in ("log_probs", "log_probs_lengths")
        }
        in_bufs["input_features"].write(padded)
        in_bufs["input_lengths"].write(np.array([rows], dtype=np.int32))
        compiled.run_by_name(sig_name, in_bufs, out_bufs)

        out_details = compiled.get_output_tensor_details(sig_name)
        out_shape = tuple(int(d) for d in out_details["log_probs"]["shape"])
        out_len = int(out_bufs["log_probs_lengths"].read(1, np.int32)[0])
        raw = out_bufs["log_probs"].read(int(np.prod(out_shape)), np.float32)
        log_probs = raw.reshape(out_shape)[0, :out_len]

        total = np.exp(log_probs).sum(axis=-1)
        if not np.allclose(total, 1.0, atol=1e-3):
            raise SystemExit(f"{w}: log_probs are not log-softmax normalized")
        text = to_text(greedy(log_probs, blank_id), id2token)
        print(f"{w}: {text}")


if __name__ == "__main__":
    main()
