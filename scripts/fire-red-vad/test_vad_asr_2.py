#!/usr/bin/env python3
# Copyright (c) 2026 Xiaomi Corporation

"""Decode each closed Silero-smoothed FireRedVAD segment with SenseVoice."""

import argparse
from pathlib import Path
import time

import numpy as np
import sherpa_onnx
import soundfile as sf

from test_onnx import OnnxModel
from test_vad_asr_1 import DEFAULT_ASR, DEFAULT_WAV, HERE, ROOT, decode_segment


class SileroStyleSmoother:
    """Threshold smoothing with a 250 ms minimum speech and silence duration."""

    def __init__(self, frame_shift, sample_rate):
        self.frame_shift = frame_shift
        self.sample_rate = sample_rate
        self.min_speech_frames = 25
        self.min_silence_frames = 25
        self.reset()

    def reset(self):
        self.frame = 0
        self.start = None
        self.speech_frames = 0
        self.silence_frames = 0
        self.segments = []

    def process(self, prob):
        is_speech = prob >= 0.5
        if self.start is None:
            if is_speech:
                self.speech_frames += 1
                if self.speech_frames >= self.min_speech_frames:
                    self.start = self.frame - self.speech_frames + 1
                    self.silence_frames = 0
            else:
                self.speech_frames = 0
        elif is_speech:
            self.silence_frames = 0
        else:
            self.silence_frames += 1
            if self.silence_frames >= self.min_silence_frames:
                end = self.frame - self.silence_frames + 1
                self.segments.append((self.start, max(self.start, end)))
                self.start = None
                self.speech_frames = 0
                self.silence_frames = 0
        self.frame += 1

    def finish(self):
        if self.start is not None:
            self.segments.append((self.start, self.frame))
            self.start = None
        return [
            (
                start * self.frame_shift / self.sample_rate,
                end * self.frame_shift / self.sample_rate,
            )
            for start, end in self.segments
        ]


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
    parser.add_argument("--output", type=Path, default=HERE / "2.txt")
    return parser.parse_args()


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
        output.write("Smoothing: Silero-style threshold and duration rules\n")
        output.write(f"Audio: {args.wav}\n\n")
        print("Smoothing: Silero-style threshold and duration rules")
        print(f"Audio: {args.wav}")
        chunk_size = sample_rate // 10
        states = vad_model.get_init_states()
        smoother = SileroStyleSmoother(vad_model.frame_shift, sample_rate)
        emitted = 0
        start_time = time.perf_counter()

        def consume(probs):
            nonlocal emitted
            for prob in probs:
                smoother.process(float(prob))
                if smoother.start is None and len(smoother.segments) > emitted:
                    start_frame, end_frame = smoother.segments[-1]
                    start = start_frame * vad_model.frame_shift / sample_rate
                    end = end_frame * vad_model.frame_shift / sample_rate
                    emitted = len(smoother.segments)
                    decode_segment(
                        recognizer, samples, sample_rate, start, end, emitted, output
                    )

        for offset in range(0, len(samples), chunk_size):
            probs, states = vad_model.accept_waveform(
                samples[offset : offset + chunk_size], states
            )
            consume(probs)
        probs, states = vad_model.input_finished(states)
        consume(probs)
        segments = smoother.finish()
        if len(segments) > emitted:
            start, end = segments[-1]
            decode_segment(
                recognizer, samples, sample_rate, start, end, len(segments), output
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
