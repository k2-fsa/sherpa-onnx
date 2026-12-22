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
from test_vad_asr_1 import decode_segment


class SileroStyleSmoother:
    """Apply Silero VAD threshold, hysteresis, and duration rules."""

    def __init__(self, frame_shift, frame_length, sample_rate):
        self.frame_shift = frame_shift
        self.frame_length = frame_length
        self.sample_rate = sample_rate
        self.threshold = 0.5
        self.min_speech_samples = int(sample_rate * 0.25)
        self.min_silence_samples = int(sample_rate * 0.25)
        self.reset()

    def reset(self):
        self.current_sample = 0
        self.start = None
        self.temp_start = 0
        self.temp_end = 0
        self.triggered = False
        self.buffer_head = 0
        self.segments = []

    def process(self, prob):
        # Match VadStreamState's handling of long segments.
        if self.current_sample - self.buffer_head > self.sample_rate * 20:
            threshold = 0.9
            min_silence_samples = int(self.sample_rate * 0.1)
        else:
            threshold = self.threshold
            min_silence_samples = self.min_silence_samples

        is_speech = self.is_speech(prob, threshold, min_silence_samples)

        if is_speech:
            if self.start is None:
                self.start = max(
                    self.current_sample
                    - 2 * self.frame_length
                    - self.min_speech_samples,
                    self.buffer_head,
                )
        else:
            if self.start is not None:
                end = self.current_sample - min_silence_samples
                self.segments.append((self.start, end))
                self.buffer_head = end
            else:
                self.buffer_head = max(
                    self.buffer_head,
                    self.current_sample
                    - 2 * self.frame_length
                    - self.min_speech_samples,
                )
            self.start = None

    def is_speech(self, prob, threshold, min_silence_samples):
        self.current_sample += self.frame_shift

        if prob > threshold and self.temp_end != 0:
            self.temp_end = 0

        if prob > threshold and self.temp_start == 0:
            self.temp_start = self.current_sample
            return False

        if prob > threshold and self.temp_start != 0 and not self.triggered:
            if self.current_sample - self.temp_start < self.min_speech_samples:
                return False

            self.triggered = True
            return True

        if prob < threshold and not self.triggered:
            self.temp_start = 0
            self.temp_end = 0
            return False

        if prob > max(threshold - 0.15, 0.01) and self.triggered:
            self.temp_end = 0
            return True

        if prob > threshold and not self.triggered:
            self.triggered = True
            return True

        if prob < threshold and self.triggered:
            if self.temp_end == 0:
                self.temp_end = self.current_sample

            if self.current_sample - self.temp_end < min_silence_samples:
                return True

            self.temp_start = 0
            self.temp_end = 0
            self.triggered = False
            return False

        return False

    def finish(self, num_samples):
        if self.start is not None:
            self.segments.append((self.start, num_samples))
            self.start = None
            self.triggered = False
        return [
            (start / self.sample_rate, end / self.sample_rate)
            for start, end in self.segments
        ]


def parse_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument("--vad-model", type=Path, required=True)
    parser.add_argument("--asr-model", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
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
        smoother = SileroStyleSmoother(
            vad_model.frame_shift, vad_model.frame_length, sample_rate
        )
        emitted = 0
        start_time = time.perf_counter()

        def consume(probs):
            nonlocal emitted
            for prob in probs:
                smoother.process(float(prob))
                if smoother.start is None and len(smoother.segments) > emitted:
                    start_sample, end_sample = smoother.segments[-1]
                    start = start_sample / sample_rate
                    end = end_sample / sample_rate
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
        segments = smoother.finish(len(samples))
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
