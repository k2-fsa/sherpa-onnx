#!/usr/bin/env python3
# Copyright (c) 2026 Xiaomi Corporation

import argparse
from collections import deque
from enum import IntEnum
from typing import Tuple

import kaldi_native_fbank as knf
import numpy as np
import onnxruntime as ort
import soundfile as sf


def get_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--model", type=str, required=True, help="Path to model.onnx")
    parser.add_argument("--wav", type=str, required=True, help="Input 16 kHz mono WAV")
    return parser.parse_args()


class OnnxModel:
    def __init__(self, filename):
        session_opts = ort.SessionOptions()
        session_opts.inter_op_num_threads = 1
        session_opts.intra_op_num_threads = 1
        self.model = ort.InferenceSession(
            filename,
            sess_options=session_opts,
            providers=["CPUExecutionProvider"],
        )

        meta = self.model.get_modelmeta().custom_metadata_map
        if meta.get("model_type") != "fire-red-vad":
            raise ValueError("Not a FireRedVAD streaming model")
        if meta.get("normalize_samples") != "0":
            raise ValueError("FireRedVAD fbank expects unnormalized PCM samples")

        self.sample_rate = int(meta["sample_rate"])
        self.frame_length = int(meta["frame_length"])
        self.frame_shift = int(meta["frame_shift"])
        self.feat_dim = int(meta["feat_dim"])
        self.num_caches = int(meta["num_caches"])
        self.cache_channels = int(meta["cache_channels"])
        self.cache_length = int(meta["cache_length"])
        self.neg_mean = np.asarray(
            [float(x) for x in meta["neg_mean"].split(",")], dtype=np.float32
        )
        self.inv_stddev = np.asarray(
            [float(x) for x in meta["inv_stddev"].split(",")], dtype=np.float32
        )
        if self.neg_mean.shape != (self.feat_dim,):
            raise ValueError(f"Invalid neg_mean shape: {self.neg_mean.shape}")
        if self.inv_stddev.shape != (self.feat_dim,):
            raise ValueError(f"Invalid inv_stddev shape: {self.inv_stddev.shape}")

        expected_shapes = {
            "feat": [1, 1, self.feat_dim],
            "caches_in": [self.num_caches, 1, self.cache_channels, self.cache_length],
        }
        for arg in self.model.get_inputs():
            if arg.shape != expected_shapes.get(arg.name):
                raise ValueError(f"Unexpected {arg.name} shape: {arg.shape}")

        opts = knf.FbankOptions()
        opts.frame_opts.samp_freq = self.sample_rate
        opts.frame_opts.frame_length_ms = self.frame_length / self.sample_rate * 1000
        opts.frame_opts.frame_shift_ms = self.frame_shift / self.sample_rate * 1000
        opts.frame_opts.dither = 0
        opts.frame_opts.snip_edges = True
        opts.mel_opts.num_bins = self.feat_dim
        self.fbank = knf.OnlineFbank(opts)
        self.next_feature_index = 0

    def get_init_states(self) -> np.ndarray:
        return np.zeros(
            (self.num_caches, 1, self.cache_channels, self.cache_length),
            dtype=np.float32,
        )

    def __call__(
        self, features: np.ndarray, states: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Decode one short feature chunk, carrying cache state frame by frame."""
        probs = []
        for feature in features:
            prob, states = self.model.run(
                ["probs", "caches_out"],
                {
                    "feat": feature.reshape(1, 1, self.feat_dim).astype(np.float32),
                    "caches_in": states,
                },
            )
            if prob.shape != (1, 1, 1):
                raise ValueError(f"Unexpected probability output shape: {prob.shape}")
            if states.shape != (
                self.num_caches, 1, self.cache_channels, self.cache_length
            ):
                raise ValueError(f"Unexpected cache output shape: {states.shape}")
            probs.append(float(prob[0, 0, 0]))
        return np.asarray(probs, dtype=np.float32), states

    def accept_waveform(
        self, samples: np.ndarray, states: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Feed audio to the online fbank and decode only newly ready frames."""
        self.fbank.accept_waveform(self.sample_rate, samples.tolist())
        features = []
        while self.next_feature_index < self.fbank.num_frames_ready:
            feature = np.asarray(
                self.fbank.get_frame(self.next_feature_index), dtype=np.float32
            )
            features.append((feature + self.neg_mean) * self.inv_stddev)
            self.next_feature_index += 1
        if not features:
            return np.empty((0,), dtype=np.float32), states
        return self(np.stack(features), states)

    def input_finished(self, states: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        self.fbank.input_finished()
        features = []
        while self.next_feature_index < self.fbank.num_frames_ready:
            feature = np.asarray(
                self.fbank.get_frame(self.next_feature_index), dtype=np.float32
            )
            features.append((feature + self.neg_mean) * self.inv_stddev)
            self.next_feature_index += 1
        if not features:
            return np.empty((0,), dtype=np.float32), states
        return self(np.stack(features), states)


class StreamVadPostprocessor:
    """Streaming probability postprocessor matching FireRedVAD defaults."""

    SILENCE = 0
    POSSIBLE_SPEECH = 1
    SPEECH = 2
    POSSIBLE_SILENCE = 3

    def __init__(self):
        self.smooth_window_size = 5
        self.speech_threshold = 0.5
        self.pad_start_frame = 5
        self.min_speech_frame = 8
        self.max_speech_frame = 2000
        self.min_silence_frame = 20
        self.reset()

    def reset(self):
        self.frame_cnt = 0
        self.smooth_window = deque()
        self.smooth_window_sum = 0.0
        self.state = self.SILENCE
        self.speech_cnt = 0
        self.silence_cnt = 0
        self.hit_max_speech = False
        self.last_speech_start_frame = -1
        self.last_speech_end_frame = -1
        self.timestamps = []

    def process(self, raw_prob: float):
        self.frame_cnt += 1
        self.smooth_window.append(raw_prob)
        self.smooth_window_sum += raw_prob
        if len(self.smooth_window) > self.smooth_window_size:
            self.smooth_window_sum -= self.smooth_window.popleft()
        is_speech = (
            self.smooth_window_sum / len(self.smooth_window)
            >= self.speech_threshold
        )

        speech_start_frame = -1
        speech_end_frame = -1
        is_speech_start = False
        is_speech_end = False

        if self.hit_max_speech:
            is_speech_start = True
            speech_start_frame = self.frame_cnt
            self.last_speech_start_frame = speech_start_frame
            self.hit_max_speech = False

        if self.state == self.SILENCE:
            if is_speech:
                self.state = self.POSSIBLE_SPEECH
                self.speech_cnt += 1
            else:
                self.silence_cnt += 1
                self.speech_cnt = 0
        elif self.state == self.POSSIBLE_SPEECH:
            if is_speech:
                self.speech_cnt += 1
                if self.speech_cnt >= self.min_speech_frame:
                    self.state = self.SPEECH
                    is_speech_start = True
                    speech_start_frame = max(
                        1,
                        self.frame_cnt - self.speech_cnt + 1 - self.pad_start_frame,
                        self.last_speech_end_frame + 1,
                    )
                    self.last_speech_start_frame = speech_start_frame
                    self.silence_cnt = 0
            else:
                self.state = self.SILENCE
                self.silence_cnt = 1
                self.speech_cnt = 0
        elif self.state == self.SPEECH:
            self.speech_cnt += 1
            if is_speech:
                self.silence_cnt = 0
                if self.speech_cnt >= self.max_speech_frame:
                    self.hit_max_speech = True
                    self.speech_cnt = 0
                    is_speech_end = True
                    speech_end_frame = self.frame_cnt
                    speech_start_frame = self.last_speech_start_frame
                    self.last_speech_start_frame = -1
                    self.last_speech_end_frame = speech_end_frame
            else:
                self.state = self.POSSIBLE_SILENCE
                self.silence_cnt += 1
        elif self.state == self.POSSIBLE_SILENCE:
            self.speech_cnt += 1
            if is_speech:
                self.state = self.SPEECH
                self.silence_cnt = 0
                if self.speech_cnt >= self.max_speech_frame:
                    self.hit_max_speech = True
                    self.speech_cnt = 0
                    is_speech_end = True
                    speech_end_frame = self.frame_cnt
                    speech_start_frame = self.last_speech_start_frame
                    self.last_speech_start_frame = -1
                    self.last_speech_end_frame = speech_end_frame
            else:
                self.silence_cnt += 1
                if self.silence_cnt >= self.min_silence_frame:
                    self.state = self.SILENCE
                    is_speech_end = True
                    speech_end_frame = self.frame_cnt
                    speech_start_frame = self.last_speech_start_frame
                    self.last_speech_end_frame = speech_end_frame
                    self.last_speech_start_frame = -1
                    self.speech_cnt = 0

        if is_speech_start:
            self.timestamps.append([max(0, speech_start_frame - 1), -1])
        if is_speech_end:
            if not self.timestamps or self.timestamps[-1][1] != -1:
                raise RuntimeError("FireRedVAD emitted speech end without a start")
            self.timestamps[-1][1] = max(0, speech_end_frame - 1)

    def finish(self):
        if self.timestamps and self.timestamps[-1][1] == -1:
            self.timestamps[-1][1] = max(0, self.frame_cnt - 1)
        return [(start / 100, end / 100) for start, end in self.timestamps]


def load_audio(filename: str) -> Tuple[np.ndarray, int]:
    data, sample_rate = sf.read(filename, always_2d=True, dtype="int16")
    samples = np.ascontiguousarray(data[:, 0])
    return samples, sample_rate


def main():
    args = get_args()
    print(vars(args))

    model = OnnxModel(filename=args.model)
    samples, sample_rate = load_audio(args.wav)
    if sample_rate != model.sample_rate:
        raise ValueError(f"Expected {model.sample_rate} Hz audio, got {sample_rate} Hz")

    audio_chunk_size = model.sample_rate // 10  # Feed 0.1 seconds at a time.
    prob_chunks = []
    states = model.get_init_states()
    postprocessor = StreamVadPostprocessor()
    for start in range(0, len(samples), audio_chunk_size):
        probs_chunk, states = model.accept_waveform(
            samples[start:start + audio_chunk_size], states
        )
        if probs_chunk.size:
            prob_chunks.append(probs_chunk)
            for prob in probs_chunk:
                postprocessor.process(float(prob))
    final_probs, states = model.input_finished(states)
    if final_probs.size:
        prob_chunks.append(final_probs)
        for prob in final_probs:
            postprocessor.process(float(prob))
    if not prob_chunks:
        raise ValueError(f"No features extracted from {args.wav}")
    probs = np.concatenate(prob_chunks)
    if not np.all(np.isfinite(probs)):
        raise ValueError("Model returned non-finite probabilities")
    if np.any(probs < 0) or np.any(probs > 1):
        raise ValueError("Model probabilities must be in [0, 1]")

    timestamps = postprocessor.finish()

    print(f"Processed {len(probs)} frames using 0.1s audio chunks")
    print(f"Speech threshold: {postprocessor.speech_threshold}")
    if not timestamps:
        print(f"Empty for {args.wav}")
        return

    for start_seconds, end_seconds in timestamps:
        end_seconds = min(end_seconds, len(samples) / model.sample_rate)
        print(f"{start_seconds:.3f} -- {end_seconds:.3f}")


if __name__ == "__main__":
    main()
