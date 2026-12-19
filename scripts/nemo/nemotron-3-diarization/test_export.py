#!/usr/bin/env python3
"""Compare FP32 ONNX probabilities and optional CLI segments with PyTorch."""

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
from scipy.optimize import linear_sum_assignment
from transformers.models.nemotron3_diarization.modeling_nemotron3_diarization import (
    Nemotron3DiarizationSpeakerCache,
)

from compare import run_cli
from export_onnx import INPUTS, OUTPUTS, load_checkpoint


PROFILES = {320: (3, 1), 640: (6, 2), 1040: (9, 4), 30400: (340, 40)}


def compare_stream(session, samples, model, extractor, latency):
    """Compare each exported step with PyTorch using the same incoming context."""
    config = model.config
    sizes = config if latency == 30400 else config.streaming_config

    reference_cache = Nemotron3DiarizationSpeakerCache(
        config.streaming_config,
        fifo_length=sizes.fifo_length,
        speaker_cache_update_period=sizes.speaker_cache_update_period,
    )
    factor = config.audio_config.subsampling_factor
    hop = extractor.hop_length
    chunk, right = PROFILES[latency]
    step = chunk * factor
    window = (chunk + right) * factor
    valid = len(samples) // hop
    history = extractor.n_fft // 2 // hop + 1
    empty = torch.empty(1, 0, config.audio_config.hidden_size)
    reference, predictions = [], []
    for start in range(0, valid, step):
        frames = min(window, valid + 1 - start)
        length = min(frames, valid - start)
        commit = min(length, step)
        left = min(start, history)
        packet = samples[(start - left) * hop : (start + window) * hop]
        features = extractor(
            packet, sampling_rate=extractor.sampling_rate, return_tensors="pt"
        )
        lookahead = max(0, (frames + factor - 1) // factor - chunk)
        context = reference_cache.get_embeds(empty)
        result = model(
            input_features=features.input_features[:, left : left + frames],
            attention_mask=features.attention_mask[:, left : left + frames],
            speaker_cache=reference_cache,
            num_lookahead_frames=lookahead,
        )
        reference.append(result.logits[:, :commit])

        audio = packet.copy()
        audio[1:] -= extractor.preemphasis * packet[:-1]
        audio = np.pad(audio, extractor.n_fft // 2)
        first = left * hop
        end = first + (frames - 1) * hop + extractor.n_fft
        inputs = [
            audio[None, first:end],
            np.int64(length),
            context.numpy(),
            np.int64(context.shape[1]),
        ]
        outputs = session.run([OUTPUTS[0]], dict(zip(INPUTS, map(np.asarray, inputs))))
        logits = torch.from_numpy(outputs[0])
        offset = context.shape[1] * factor
        predictions.append(logits[:, offset : offset + commit])
    expected = torch.cat(reference, dim=1).sigmoid()
    actual = torch.cat(predictions, dim=1).sigmoid()
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-4)
    differences = ((actual > 0.5) != (expected > 0.5)).sum().item()
    if differences:
        raise AssertionError(f"{differences} activity decisions differ from PyTorch")
    print(
        f"{latency} ms: frames={actual.shape[1]}, "
        f"max probability error={(expected-actual).abs().max():.6g}, "
        f"different decisions={differences}",
        flush=True,
    )
    return expected


def check_cli(cli, model, wav, latency, expected):
    """Compare final C++ turns after one global assignment of speaker IDs."""
    turns, _ = run_cli(cli, model, wav, latency)
    reference = (expected[0] > 0.5).numpy()
    actual = np.zeros_like(reference)
    for start, end, label in turns:
        speaker = int(label.removeprefix("speaker_"))
        first, stop = round(start * 100), round(end * 100)
        if not 0 <= first < stop <= len(reference):
            raise AssertionError(f"Invalid CLI interval: {start} to {end}")
        actual[first:stop, speaker] = True

    costs = (reference[:, :, None] != actual[:, None, :]).sum(axis=0)
    rows, columns = linear_sum_assignment(costs)
    differences = costs[rows, columns].sum()
    if differences:
        raise AssertionError(
            f"{differences} CLI activity decisions differ from PyTorch"
        )
    print(f"CLI: {len(turns)} turns, {reference.size} matching activity decisions")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument("--cli", type=Path, help="Also compare streaming C++ turns")
    parser.add_argument("--latency-ms", type=int, choices=PROFILES)
    args = parser.parse_args()
    model, extractor = load_checkpoint(args.checkpoint_dir)
    samples, rate = sf.read(args.wav, dtype="float32")
    if (
        rate != extractor.sampling_rate
        or samples.ndim != 1
        or len(samples) < extractor.hop_length
    ):
        raise ValueError("Expected at least 10 ms of 16 kHz mono samples")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(args.model), options, providers=["CPUExecutionProvider"]
    )
    for latency in [args.latency_ms] if args.latency_ms else PROFILES:
        expected = compare_stream(session, samples, model, extractor, latency)
        if args.cli:
            check_cli(args.cli, args.model, args.wav, latency, expected)


if __name__ == "__main__":
    main()
