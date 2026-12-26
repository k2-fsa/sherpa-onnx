#!/usr/bin/env python3
#
# Copyright (c)  2026  Xiaomi Corporation
# Copyright (c)  2026  Pingfeng Luo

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


PROFILES = {
    240: "ultra_low_latency",
    480: "very_low_latency",
    720: "low_latency",
    27200: None,
}


def streaming_inputs(processor, samples):
    """Use the checkpoint processor's sample boundaries and final-chunk policy."""
    rate = processor.feature_extractor.sampling_rate
    frame = 0
    while True:
        first = frame == 0
        start = 0 if first else processor.audio_chunk_start(frame)
        size = (
            processor.num_samples_first_audio_chunk
            if first
            else processor.num_samples_per_audio_chunk
        )
        packet = samples[start : start + size]
        last = len(packet) < size
        inputs = processor(
            packet,
            sampling_rate=rate,
            is_streaming=True,
            is_first_audio_chunk=first,
            is_last_audio_chunk=last,
            return_tensors="pt",
        )
        yield frame, inputs
        if last:
            break
        frame += processor.num_mel_frames_per_step


def recording_inputs(features, config, valid):
    """Slice the 30.4 s profile from one centered spectrogram."""
    factor = config.audio_config.subsampling_factor
    step = config.chunk_length * factor
    window = step + config.chunk_right_context * factor
    for start in range(0, valid, step):
        end = start + window
        chunk = features.input_features[:, start:end]
        embeds = (chunk.shape[1] + factor - 1) // factor
        yield start, {
            "input_features": chunk,
            "attention_mask": features.attention_mask[:, start:end],
            "num_lookahead_frames": max(0, embeds - config.chunk_length),
        }


def compare_stream(session, samples, model, processor, chunk_size_ms):
    """Compare each exported step with PyTorch using the same incoming context."""
    config = model.config
    extractor = processor.feature_extractor
    hop = extractor.hop_length
    valid = len(samples) // hop
    mode = PROFILES[chunk_size_ms]
    if mode:
        processor.set_streaming_mode(mode)
        step = processor.num_mel_frames_per_step
        windows = streaming_inputs(processor, samples)
        sizes = config.streaming_config
    else:
        features = processor(
            samples, sampling_rate=extractor.sampling_rate, return_tensors="pt"
        )
        windows = recording_inputs(features, config, valid)
        step = config.chunk_length * config.audio_config.subsampling_factor
        sizes = config
    if step * hop * 1000 != chunk_size_ms * extractor.sampling_rate:
        raise AssertionError("Chunk size disagrees with the checkpoint")

    reference_cache = Nemotron3DiarizationSpeakerCache(
        config.streaming_config,
        fifo_length=sizes.fifo_length,
        speaker_cache_update_period=sizes.speaker_cache_update_period,
    )
    factor = config.audio_config.subsampling_factor
    audio = samples.copy()
    audio[1:] -= extractor.preemphasis * samples[:-1]
    audio = np.pad(audio, extractor.n_fft // 2)
    empty = torch.empty(1, 0, config.audio_config.hidden_size)
    reference, predictions = [], []
    for start, batch in windows:
        frames = batch["input_features"].shape[1]
        length = batch["attention_mask"].sum().item()
        context = reference_cache.get_embeds(empty)
        result = model(**batch, speaker_cache=reference_cache)
        commit = min(length, result.logits.shape[1])
        reference.append(result.logits[:, :commit])

        first = start * hop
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
    if expected.shape[1] != valid:
        raise AssertionError(f"Expected {valid} frames, got {expected.shape[1]}")
    if not mode:
        expected = model(**features).logits[:, :valid].sigmoid()
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-4)
    differences = ((actual > 0.5) != (expected > 0.5)).sum().item()
    if differences:
        raise AssertionError(f"{differences} activity decisions differ from PyTorch")
    print(
        f"chunk={chunk_size_ms} ms: frames={actual.shape[1]}, "
        f"max probability error={(expected-actual).abs().max():.6g}, "
        f"different decisions={differences}",
        flush=True,
    )
    return expected


def check_cli(cli, model, wav, chunk_size_ms, expected):
    """Compare final C++ turns after one global assignment of speaker IDs."""
    turns, _ = run_cli(cli, model, wav, chunk_size_ms)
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
    parser.add_argument("--chunk-size-ms", type=int, choices=PROFILES)
    args = parser.parse_args()
    model, processor = load_checkpoint(args.checkpoint_dir)
    extractor = processor.feature_extractor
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
    for chunk_ms in [args.chunk_size_ms] if args.chunk_size_ms else PROFILES:
        expected = compare_stream(session, samples, model, processor, chunk_ms)
        if args.cli:
            check_cli(args.cli, args.model, args.wav, chunk_ms, expected)


if __name__ == "__main__":
    main()
