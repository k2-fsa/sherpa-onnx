#!/usr/bin/env python3
# Copyright (c) 2026 Xiaomi Corporation

"""Decode each closed FireRedVAD segment with the repository SenseVoice model."""

import argparse
from pathlib import Path
import time

import numpy as np
import sherpa_onnx
import soundfile as sf

from test_onnx import OnnxModel, StreamVadPostprocessor


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DEFAULT_WAV = Path.home() / "Downloads" / "lei-jun-test.wav"
DEFAULT_ASR = ROOT / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"


def parse_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--wav", type=Path, default=DEFAULT_WAV)
    parser.add_argument("--vad-model", type=Path, default=HERE / "fire_red_vad.onnx")
    parser.add_argument(
        "--asr-model", type=Path, default=DEFAULT_ASR / "model.int8.onnx"
    )
    parser.add_argument("--tokens", type=Path, default=DEFAULT_ASR / "tokens.txt")
    parser.add_argument("--output", type=Path, default=HERE / "1.txt")
    return parser.parse_args()


def decode_segment(recognizer, samples, sample_rate, start, end, index, output):
    start_sample = max(0, int(start * sample_rate))
    end_sample = min(len(samples), int(end * sample_rate))
    segment = samples[start_sample:end_sample].astype(np.float32) / 32768
    stream = recognizer.create_stream()
    stream.accept_waveform(sample_rate, segment)
    recognizer.decode_stream(stream)
    text = stream.result.text
    output.write(f"\n{index}: {start:.3f} -- {end:.3f}\n{text}\n")
    output.flush()


def main():
    args = parse_args()
    samples, sample_rate = sf.read(args.wav, dtype="int16", always_2d=True)
    samples = np.ascontiguousarray(samples[:, 0])
    vad_model = OnnxModel(str(args.vad_model))
    if sample_rate != vad_model.sample_rate:
        raise ValueError(
            f"Expected {vad_model.sample_rate} Hz audio, got {sample_rate} Hz"
        )
    recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(args.asr_model), tokens=str(args.tokens), num_threads=2, use_itn=True
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        output.write("Smoothing: FireRedVAD native\n")
        output.write(f"Audio: {args.wav}\n\n")
        print("Smoothing: FireRedVAD native")
        print(f"Audio: {args.wav}")
        chunk_size = sample_rate // 10
        states = vad_model.get_init_states()
        smoother = StreamVadPostprocessor()
        emitted = 0
        start_time = time.perf_counter()

        def consume(probs):
            nonlocal emitted
            for prob in probs:
                smoother.process(float(prob))
                if smoother.timestamps and smoother.timestamps[-1][1] != -1:
                    if len(smoother.timestamps) > emitted:
                        start_frame, end_frame = smoother.timestamps[-1]
                        start = start_frame * vad_model.frame_shift / sample_rate
                        end = end_frame * vad_model.frame_shift / sample_rate
                        emitted = len(smoother.timestamps)
                        decode_segment(
                            recognizer,
                            samples,
                            sample_rate,
                            start,
                            end,
                            emitted,
                            output,
                        )

        for offset in range(0, len(samples), chunk_size):
            probs, states = vad_model.accept_waveform(
                samples[offset : offset + chunk_size], states
            )
            consume(probs)
        probs, states = vad_model.input_finished(states)
        consume(probs)
        timestamps = smoother.finish()
        if len(timestamps) > emitted:
            start, end = timestamps[-1]
            decode_segment(
                recognizer, samples, sample_rate, start, end, len(timestamps), output
            )
        elapsed = time.perf_counter() - start_time
        audio_duration = len(samples) / sample_rate
        summary = (
            f"\nAudio duration: {audio_duration:.3f} seconds\n"
            f"Elapsed VAD+ASR time: {elapsed:.3f} seconds\n"
            f"RTF: {elapsed / audio_duration:.4f}\n"
        )
        output.write(summary)
        output.flush()
        print(summary, flush=True)
        print(f"\nResults written to {args.output}")


if __name__ == "__main__":
    main()
