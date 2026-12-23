#!/usr/bin/env python3
# Copyright (c) 2026 Tran Hoai Phu. Apache-2.0.
"""Test exported Qwen3-ASR / Rumble-2-Flash ONNX models with sherpa-onnx."""

import argparse
import time

import numpy as np
import sherpa_onnx
import soundfile as sf


def get_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--conv-frontend", type=str, required=True)
    p.add_argument("--encoder", type=str, required=True)
    p.add_argument("--decoder", type=str, required=True)
    p.add_argument("--tokenizer", type=str, required=True)
    p.add_argument("--wav", type=str, required=True)
    p.add_argument("--num-threads", type=int, default=4)
    p.add_argument("--max-total-len", type=int, default=512)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--language", type=str, default="")
    p.add_argument("--hotwords", type=str, default="")
    return p.parse_args()


def main():
    args = get_args()
    samples, sample_rate = sf.read(args.wav, dtype="float32")
    if samples.ndim > 1:
        samples = samples[:, 0]
    samples = np.ascontiguousarray(samples, dtype=np.float32)

    recognizer = sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
        conv_frontend=args.conv_frontend,
        encoder=args.encoder,
        decoder=args.decoder,
        tokenizer=args.tokenizer,
        num_threads=args.num_threads,
        sample_rate=16000,
        feature_dim=128,
        provider="cpu",
        max_total_len=args.max_total_len,
        max_new_tokens=args.max_new_tokens,
        hotwords=args.hotwords,
    )

    t0 = time.time()
    stream = recognizer.create_stream()
    if args.language:
        stream.set_option("language", args.language)
    stream.accept_waveform(sample_rate, samples)
    recognizer.decode_stream(stream)
    elapsed = time.time() - t0

    duration = len(samples) / sample_rate
    text = stream.result.text.strip()
    print(f"wav: {args.wav} ({duration:.2f}s)")
    print(f"text: {text}")
    print(f"elapsed: {elapsed:.3f}s, RTF: {elapsed / duration:.3f}")
    assert len(text) > 0, f"Empty transcript for {args.wav}"


if __name__ == "__main__":
    main()
