#!/usr/bin/env python3
#
# Copyright (c)  2026  Xiaomi Corporation
# Copyright (c)  2026  Pingfeng Luo

"""Test streaming speaker diarization with Nemotron 3."""

import argparse
import math
from pathlib import Path

import onnx

from compare import read_rttm, run_cli, score


# AMI EN2002d, 60 s, zero collar, overlap included. Each entry records
# the number of turns, the speaker count and DER in percentage points.
BASELINES = {
    "fp32": {
        320: (49, 4, 32.9538),
        640: (48, 4, 32.6531),
        1040: (51, 4, 33.4479),
        30400: (43, 3, 29.5381),
    },
    "int8": {
        320: (44, 4, 31.7723),
        640: (42, 4, 30.3545),
        1040: (44, 4, 30.4834),
        30400: (42, 4, 29.4307),
    },
}


CHUNK_SIZE_MS = {320: 240, 640: 480, 1040: 720, 30400: 27200}


def nemo_name(latency):
    return f"nemo-{latency}.rttm"


def run_case(args, latency, reference, baseline):
    expected_turns, expected_speakers, baseline_der = baseline
    actual, duration = run_cli(args.cli, args.model, args.wav, CHUNK_SIZE_MS[latency])
    total, miss, false_alarm, confusion = score(reference, actual, duration)
    der = 100 * (miss + false_alarm + confusion) / total

    turns = len(actual)
    speakers = len({turn[2] for turn in actual})
    if turns != expected_turns or speakers != expected_speakers:
        raise RuntimeError(
            f"{latency} ms: expected {expected_turns} turns/{expected_speakers} "
            f"speakers, got {turns} turns/{speakers} speakers"
        )
    # The stored DER baselines have four decimal places.
    if round(der, 4) > baseline_der + args.der_tolerance:
        raise RuntimeError(
            f"{latency} ms: DER {der:.4f}% exceeds baseline {baseline_der:.4f}% "
            f"by more than {args.der_tolerance:.4f} percentage points"
        )
    label = f"{latency} ms"
    report = f"{label}: {turns} turns, {speakers} speakers, DER {der:.4f}%"
    if args.build:
        nemo = read_rttm(args.build / nemo_name(latency))
        disagreement = sum(score(nemo, actual, duration)[1:])
        if disagreement > args.max_disagreement_seconds + 1e-9:
            raise RuntimeError(
                f"{label}: disagreement {disagreement:.4f} speaker-seconds "
                f"exceeds {args.max_disagreement_seconds:.4f}"
            )
        report += f", disagreement {disagreement:.4f} speaker-seconds"
    print(report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--build", type=Path, help="Directory with four NeMo RTTMs")
    parser.add_argument(
        "--der-tolerance",
        type=float,
        default=1.0,
        help="Allowed DER increase over the fixed baseline in percentage points",
    )
    parser.add_argument("--max-disagreement-seconds", type=float)
    args = parser.parse_args()
    if args.max_disagreement_seconds is not None and not args.build:
        parser.error("--max-disagreement-seconds requires --build")
    if args.max_disagreement_seconds is None:
        args.max_disagreement_seconds = 3.0
    for value in (args.der_tolerance, args.max_disagreement_seconds):
        if not math.isfinite(value) or value < 0:
            parser.error("Tolerances must be finite and nonnegative")

    graph = onnx.load(args.model, load_external_data=False)
    metadata = {prop.key: prop.value for prop in graph.metadata_props}
    del graph
    precision = metadata.get("precision")
    if (
        metadata.get("source") != "nvidia/Nemotron-3-Diarization"
        or metadata.get("model_revision") != "f667ed73aee57d40cc39428eb768b4fd87a0a29e"
        or precision not in BASELINES
    ):
        parser.error("Expected a model exported by export_onnx.py")
    profiles = BASELINES[precision]
    if args.build:
        for latency in profiles:
            path = args.build / nemo_name(latency)
            if not path.is_file():
                parser.error(f"Missing NeMo reference: {path}")

    print(
        f"Testing {precision.upper()} model at {metadata['model_revision']}", flush=True
    )
    reference = read_rttm(args.reference)
    for latency, baseline in profiles.items():
        run_case(args, latency, reference, baseline)


if __name__ == "__main__":
    main()
