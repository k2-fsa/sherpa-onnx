#!/usr/bin/env python3
# Copyright (c)  2026  Darshith-845

"""
Decode waves with a NeMo CTC LiteRT (.tflite) model exported by
export-tflite-ctc-non-streaming.py, using ai_edge_litert on the CPU.

Usage:

    ./test-tflite-ctc-non-streaming.py \\
        --model ./model.tflite \\
        --tokens ./tokens.txt \\
        ./0.wav ./1.wav

With --onnx, each wave is also decoded with the ONNX model of
export-onnx-ctc-non-streaming.py, and the script exits with an error if the
text differs or the log-probs differ by more than --max-diff. With
--check-padding, each wave is also run with every signature long enough for
it, and the log-probs on its valid frames must match within --max-diff.
"""

import argparse

import kaldi_native_fbank as knf
import numpy as np
import soundfile as sf
from ai_edge_litert.compiled_model import CompiledModel, HardwareAccelerator


def get_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--model", type=str, required=True, help="model.tflite")
    parser.add_argument("--tokens", type=str, required=True, help="tokens.txt")
    parser.add_argument(
        "--normalize-type",
        type=str,
        default="per_feature",
        help="normalize_type of the model: per_feature, or an empty string",
    )
    parser.add_argument(
        "--onnx",
        type=str,
        default="",
        help="If given, compare with this model.onnx of the same model",
    )
    parser.add_argument(
        "--check-padding",
        action="store_true",
        help="Run each wave with every signature that fits it and compare",
    )
    parser.add_argument(
        "--max-diff",
        type=float,
        default=1e-3,
        help="Largest allowed absolute difference in log-probs",
    )
    parser.add_argument("waves", nargs="+", help="16 kHz mono waves")
    return parser.parse_args()


def load_tokens(filename: str):
    id2token = dict()
    with open(filename, encoding="utf-8") as f:
        for line in f:
            # Split at the last space, so that a space token keeps its name.
            t, idx = line.rstrip("\n").rsplit(" ", maxsplit=1)
            id2token[int(idx)] = t
    return id2token


def compute_features(audio: np.ndarray, normalize_type: str) -> np.ndarray:
    """The same features as test-onnx-ctc-non-streaming.py. Returns (T, 80)."""
    opts = knf.FbankOptions()
    opts.frame_opts.dither = 0
    opts.frame_opts.remove_dc_offset = False
    opts.frame_opts.window_type = "hann"
    opts.mel_opts.low_freq = 0
    opts.mel_opts.num_bins = 80
    opts.mel_opts.is_librosa = True

    fbank = knf.OnlineFbank(opts)
    fbank.accept_waveform(16000, audio)
    x = np.stack([fbank.get_frame(i) for i in range(fbank.num_frames_ready)])

    if normalize_type == "per_feature":
        mean = x.mean(axis=0, keepdims=True)
        stddev = x.std(axis=0, ddof=1, keepdims=True) + 1e-5
        x = (x - mean) / stddev
    elif normalize_type != "":
        raise ValueError(f"Unsupported normalize_type {normalize_type}")
    return x.astype(np.float32)


def greedy(log_probs: np.ndarray, blank_id: int):
    ans = []
    prev = -1
    for k in log_probs.argmax(axis=-1).tolist():
        if k != blank_id and k != prev:
            ans.append(k)
        prev = k
    return ans


def to_text(ids, id2token) -> str:
    return "".join(id2token[i] for i in ids).replace("\u2581", " ").strip()


def max_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        return float("inf")
    diff = float(np.abs(a - b).max())
    # NaN would pass any "diff > max_diff" check
    return diff if np.isfinite(diff) else float("inf")


class TfliteModel:
    def __init__(self, filename: str):
        self.compiled = CompiledModel.from_file(
            filename, hardware_accel=HardwareAccelerator.CPU
        )
        sigs = []
        for name in self.compiled.get_signature_list():
            details = self.compiled.get_input_tensor_details(name)
            rows = int(details["input_features"]["shape"][1])
            sigs.append((rows, name))
        self.signatures = sorted(sigs)

    def fitting(self, rows: int):
        return [(r, n) for r, n in self.signatures if r >= rows]

    def run(self, x: np.ndarray, sig_name: str) -> np.ndarray:
        """x is (T, 80). Returns the log_probs of the valid frames (F, V)."""
        compiled = self.compiled
        details = compiled.get_input_tensor_details(sig_name)
        rows = int(details["input_features"]["shape"][1])
        padded = np.zeros((1, rows, 80), dtype=np.float32)
        padded[0, : x.shape[0]] = x

        in_bufs = {
            name: compiled.create_input_buffer_by_name(sig_name, name)
            for name in ("input_features", "input_lengths")
        }
        out_bufs = {
            name: compiled.create_output_buffer_by_name(sig_name, name)
            for name in ("log_probs", "log_probs_lengths")
        }
        in_bufs["input_features"].write(padded)
        in_bufs["input_lengths"].write(np.array([x.shape[0]], dtype=np.int32))
        compiled.run_by_name(sig_name, in_bufs, out_bufs)

        out_details = compiled.get_output_tensor_details(sig_name)
        out_shape = tuple(int(d) for d in out_details["log_probs"]["shape"])
        out_len = int(out_bufs["log_probs_lengths"].read(1, np.int32)[0])
        raw = out_bufs["log_probs"].read(int(np.prod(out_shape)), np.float32)
        return raw.reshape(out_shape)[0, :out_len]


class OnnxModel:
    def __init__(self, filename: str):
        import onnxruntime as ort

        self.session = ort.InferenceSession(
            filename, providers=["CPUExecutionProvider"]
        )

    def run(self, x: np.ndarray) -> np.ndarray:
        """x is (T, 80). Returns log_probs (F, V)."""
        inputs = self.session.get_inputs()
        return self.session.run(
            [self.session.get_outputs()[0].name],
            {
                inputs[0].name: x.T[None],
                inputs[1].name: np.array([x.shape[0]], dtype=np.int64),
            },
        )[0][0]


def main():
    args = get_args()
    id2token = load_tokens(args.tokens)
    blank_id = len(id2token) - 1
    assert id2token[blank_id] == "<blk>", id2token[blank_id]

    model = TfliteModel(args.model)
    print("signatures (input rows, name):", model.signatures)
    onnx_model = OnnxModel(args.onnx) if args.onnx else None

    failed = False
    for w in args.waves:
        samples, sample_rate = sf.read(w, dtype="float32", always_2d=True)
        samples = samples[:, 0]
        if sample_rate != 16000:
            import librosa

            samples = librosa.resample(samples, orig_sr=sample_rate, target_sr=16000)
        x = compute_features(samples, args.normalize_type)

        fitting = model.fitting(x.shape[0])
        if not fitting:
            raise SystemExit(
                f"{w}: {x.shape[0]} rows exceeds the longest signature "
                f"({model.signatures[-1][0]})"
            )
        sig_name = fitting[0][1]
        log_probs = model.run(x, sig_name)

        total = np.exp(log_probs).sum(axis=-1)
        if not np.allclose(total, 1.0, atol=1e-3):
            raise SystemExit(f"{w}: log_probs are not log-softmax normalized")

        text = to_text(greedy(log_probs, blank_id), id2token)
        print(f"{w} ({x.shape[0]} rows, {sig_name}): {text}")

        if args.check_padding:
            for _, name in fitting[1:]:
                other = model.run(x, name)
                diff = max_abs_diff(other, log_probs)
                failed |= diff > args.max_diff
                print(f"  {name} vs {sig_name}: max abs diff {diff:.3g}")

        if onnx_model is not None:
            ref = onnx_model.run(x)
            ref_text = to_text(greedy(ref, blank_id), id2token)
            diff = max_abs_diff(ref, log_probs)
            same_text = ref_text == text
            failed |= not same_text or diff > args.max_diff
            print(f"  onnx: {ref_text}")
            print(f"  vs onnx: max abs diff {diff:.3g}, same text: {same_text}")

    if failed:
        raise SystemExit("Some checks failed")


if __name__ == "__main__":
    main()
