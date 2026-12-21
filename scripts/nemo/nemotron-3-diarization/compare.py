#!/usr/bin/env python3
#
# Copyright (c)  2026  Xiaomi Corporation
# Copyright (c)  2026  Pingfeng Luo

"""Compare one sherpa-onnx CLI run with single-recording RTTMs, including overlap."""

import argparse
import math
import re
import subprocess
import wave
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def read_rttm(path):
    turns = []
    recordings = set()
    for line in path.read_text().splitlines():
        fields = line.split()
        if not fields or fields[0] != "SPEAKER":
            continue
        recordings.add((fields[1], fields[2]))
        start = float(fields[3])
        turns.append((start, start + float(fields[4]), fields[7]))
    if len(recordings) != 1:
        raise ValueError(f"Expected one recording and channel in {path}")
    return turns


def activity(turns, edges):
    labels = sorted({label for _, _, label in turns})
    active = np.zeros((len(edges) - 1, len(labels)), dtype=bool)
    for start, end, label in turns:
        left, right = np.searchsorted(edges, [start, end])
        active[left:right, labels.index(label)] = True
    return active.astype(np.float64)


def score(reference, hypothesis, duration):
    """Use exact interval lengths, a global speaker assignment and zero collar."""
    turns = reference + hypothesis
    if any(not 0 <= start < end for start, end, _ in turns):
        raise ValueError("Invalid time interval")
    edges = np.unique(
        [0, duration] + [time for turn in turns for time in turn[:2] if time < duration]
    )
    lengths = np.diff(edges)
    ref = activity(reference, edges)
    hyp = activity(hypothesis, edges)
    overlaps = (ref.T * lengths) @ hyp
    rows, cols = linear_sum_assignment(-overlaps)
    correct = overlaps[rows, cols].sum()
    ref_count, hyp_count = ref.sum(axis=1), hyp.sum(axis=1)
    total = lengths @ ref_count
    if total == 0:
        raise ValueError("Reference contains no speech in the scoring region")
    miss = lengths @ np.maximum(ref_count - hyp_count, 0)
    false_alarm = lengths @ np.maximum(hyp_count - ref_count, 0)
    confusion = max(0.0, lengths @ np.minimum(ref_count, hyp_count) - correct)
    return total, miss, false_alarm, confusion


def run_cli(cli, model, wav, chunk_size_ms):
    with wave.open(str(wav)) as audio:
        duration = audio.getnframes() / audio.getframerate()
    output = subprocess.check_output(
        [
            str(cli.resolve()),
            f"--model={model}",
            "--num-threads=2",
            f"--chunk-size-ms={chunk_size_ms}",
            str(wav),
        ],
        text=True,
    )
    actual = []
    for line in output.strip().splitlines():
        match = re.fullmatch(r"([0-9.]+) -- ([0-9.]+) (speaker_\d+)", line)
        if not match:
            raise ValueError(f"Unexpected diarization output: {line}")
        start, end = float(match[1]), float(match[2])
        if not 0 <= start < end <= duration + 0.0005:
            raise ValueError(f"Invalid speech interval: {line}")
        actual.append((start, end, match[3]))
    return actual, duration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cli", "model", "wav", "reference", "nemo"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--onnx", type=Path)
    parser.add_argument(
        "--chunk-size-ms", type=int, choices=[0, 240, 480, 720, 27200], default=0
    )
    parser.add_argument("--max-disagreement-seconds", type=float)
    args = parser.parse_args()
    limit = args.max_disagreement_seconds
    if limit is not None and (not math.isfinite(limit) or limit < 0):
        parser.error("--max-disagreement-seconds must be finite and nonnegative")

    actual, duration = run_cli(args.cli, args.model, args.wav, args.chunk_size_ms)
    reference = read_rttm(args.reference)
    nemo = read_rttm(args.nemo)
    systems = {"sherpa-onnx": actual, "NeMo-Speech.cpp": nemo}
    if args.onnx:
        systems["ONNX reference"] = read_rttm(args.onnx)
    for name, turns in systems.items():
        total, miss, false_alarm, confusion = score(reference, turns, duration)
        errors = miss + false_alarm + confusion
        print(
            f"{name}: {len(turns)} turns, {len({turn[2] for turn in turns})} speakers, "
            f"miss={miss/total:.4%}, FA={false_alarm/total:.4%}, "
            f"confusion={confusion/total:.4%}, DER={errors/total:.4%}"
        )
    disagreement = sum(score(nemo, actual, duration)[1:])
    print(f"sherpa-onnx vs NeMo-Speech.cpp: {disagreement:.4f} speaker-seconds")
    if limit is not None and disagreement > limit + 1e-9:
        raise SystemExit(
            "Speaker activity disagreement exceeds the requested tolerance"
        )


if __name__ == "__main__":
    main()
