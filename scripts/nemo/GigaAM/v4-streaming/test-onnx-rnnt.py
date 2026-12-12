#!/usr/bin/env python3
"""Decode the fixed-context GigaAM-v4 ONNX graphs one PCM packet at a time."""

import argparse
import json
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort
import sentencepiece as spm


def run(session, *inputs):
    return session.run(
        None, dict(zip((x.name for x in session.get_inputs()), inputs, strict=True))
    )


def mel_packets(wav, window, filterbank):
    # Keep the samples needed for the next uncentred Hann window.
    tail = np.empty(0, dtype=np.float32)
    remaining = wav.getnframes()
    while remaining:
        count = min(10240, remaining)
        pcm = wav.readframes(count)
        if len(pcm) != count * 2:
            raise ValueError("Truncated PCM data")
        remaining -= count
        samples = np.concatenate(
            (tail, np.frombuffer(pcm, "<i2").astype(np.float32) / 32768)
        )
        if samples.size < window.size:
            tail = samples
            continue
        frames = np.lib.stride_tricks.sliding_window_view(samples, window.size)[::160]
        power = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2
        mel = np.log(np.clip(power @ filterbank, 1e-9, 1e9))
        tail = samples[len(frames) * 160 :]
        yield mel.T.astype(np.float32)


def transcribe(model_dir, path, head):
    config = json.loads((model_dir / "streaming.json").read_text())
    prefix = config["model_name"]
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3

    def load(name):
        return ort.InferenceSession(
            str(model_dir / name), options, providers=["CPUExecutionProvider"]
        )

    front = load(config["frontend"]["file"])
    step = load(config["step"]["file"])
    predictor = load(f"{prefix}_{head}_decoder.onnx")
    joint = load(f"{prefix}_{head}_joint.onnx")
    tokenizer = spm.SentencePieceProcessor(
        model_file=str(model_dir / f"{prefix}_{head}_tokenizer.model")
    )
    blank = tokenizer.get_piece_size()

    def zero_states(spec):
        return [np.zeros(entry["shape"], dtype=entry["dtype"]) for entry in spec]

    front_state = zero_states(config["frontend"]["states"])
    enc_state = [
        np.zeros(1, np.int64),
        np.zeros(1, np.int64),
        *zero_states(config["states"]),
    ]
    hidden = np.zeros((1, 1, predictor.get_inputs()[1].shape[-1]), np.float32)
    predicted, h, c = run(predictor, np.array([[blank]], np.int64), hidden, hidden)
    tokens = []
    with np.load(model_dir / "mel.npz") as features:
        window, filterbank = features["window"], features["filterbank"]
    pending = np.empty((filterbank.shape[1], 0), np.float32)
    chunk = (
        round(config["future_context_ms"] / config["frame_shift_ms"])
        * config["subsampling_factor"]
    )

    def decode(mel, length):
        nonlocal predicted, h, c, front_state, enc_state
        encoded_input, valid, *front_state = run(
            front, mel[None], np.array([length], np.int64), *front_state
        )
        encoded, valid, *enc_state = run(step, encoded_input, valid, *enc_state)
        for t in range(int(valid[0])):
            for _ in range(10):  # v4 max_symbols_per_step
                (scores,) = run(
                    joint, encoded[:, :, t : t + 1], predicted.transpose(0, 2, 1)
                )
                token = int(scores.argmax())
                if token == blank:
                    break
                tokens.append(token)
                predicted, h, c = run(predictor, np.array([[token]], np.int64), h, c)

    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (
            16000,
            1,
            2,
        ):
            raise ValueError("Expected 16 kHz mono PCM16 WAV")
        for packet in mel_packets(wav, window, filterbank):
            pending = np.concatenate((pending, packet), axis=1)
            while pending.shape[1] >= chunk:
                decode(pending[:, :chunk], chunk)
                pending = pending[:, chunk:]
            yield "partial", tokenizer.decode(tokens).rstrip("\ufffd")
    length = pending.shape[1]
    if length:
        decode(np.pad(pending, ((0, 0), (0, chunk - length))), length)
    yield "final", tokenizer.decode(tokens)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--head", choices=("e2e", "raw"), default="e2e")
    parser.add_argument("wav", type=Path)
    args = parser.parse_args()
    previous = ""
    for kind, text in transcribe(args.model_dir, args.wav, args.head):
        if kind == "final" or text != previous:
            print(kind, text, flush=True)
        previous = text
