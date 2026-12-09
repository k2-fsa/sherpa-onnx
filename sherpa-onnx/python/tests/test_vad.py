# sherpa-onnx/python/tests/test_vad.py
#
# To run this single test, use
#
#  ctest --verbose -R  test_vad_py

import unittest
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import sherpa_onnx

# Put silero_vad.onnx from
# https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
# ten-vad.onnx from
# https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx
# and a 16 kHz, 16-bit mono speech.wav in this folder.
d = "/tmp/sherpa-test-data/vad"


def read_wave(wave_filename: str) -> np.ndarray:
    with wave.open(wave_filename) as f:
        assert f.getframerate() == 16000, f.getframerate()
        assert f.getnchannels() == 1, f.getnchannels()
        assert f.getsampwidth() == 2, f.getsampwidth()
        samples = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16)
    return samples.astype(np.float32) / 32768


class TestVoiceActivityDetector(unittest.TestCase):
    def test_flush_in_the_middle_of_speech(self):
        model = f"{d}/silero_vad.onnx"
        wave_filename = f"{d}/speech.wav"

        if not Path(model).is_file() or not Path(wave_filename).is_file():
            print("skipping test_flush_in_the_middle_of_speech()")
            return

        config = sherpa_onnx.VadModelConfig()
        config.silero_vad.model = model
        config.sample_rate = 16000
        window_size = config.silero_vad.window_size

        vad = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=30)

        samples = read_wave(wave_filename)
        num_fed = 0
        while num_fed < len(samples) and not vad.is_speech_detected():
            chunk = samples[num_fed : num_fed + window_size]
            vad.accept_waveform(chunk)
            num_fed += len(chunk)
        self.assertTrue(vad.is_speech_detected())

        # fewer samples than a window, so they wait in the internal buffer
        chunk = samples[num_fed : num_fed + 300]
        vad.accept_waveform(chunk)
        num_fed += len(chunk)

        vad.flush()
        self.assertFalse(vad.empty())
        self.assertEqual(vad.front.start + len(vad.front.samples), num_fed)


class TestSharedVad(unittest.TestCase):
    def config(self, family):
        filename = "silero_vad.onnx" if family == "silero_vad" else "ten-vad.onnx"
        model = Path(d) / filename
        if not model.is_file():
            self.skipTest(f"Missing {model}")
        config = sherpa_onnx.VadModelConfig()
        getattr(config, family).model = str(model)
        config.sample_rate = 16000
        return config

    def audio(self):
        filename = Path(d) / "speech.wav"
        if not filename.is_file():
            self.skipTest(f"Missing {filename}")
        return read_wave(str(filename))

    def test_legacy_model_api(self):
        samples = self.audio()
        for family in ("silero_vad", "ten_vad"):
            with self.subTest(family=family):
                config = self.config(family)
                model = sherpa_onnx.VadModel.create(config)
                size = model.window_size()
                windows = [
                    samples[i : i + size] for i in range(0, len(samples) - size, size)
                ]
                expected = [model.is_speech(w) for w in windows]
                self.assertTrue(any(expected))
                model.reset()
                self.assertEqual([model.is_speech(w) for w in windows], expected)
                self.assertEqual(model.min_silence_duration_samples(), 8000)
                self.assertEqual(model.min_speech_duration_samples(), 4000)

    def drain(self, vad, stream=None):
        segments = []
        while not (vad.empty() if stream is None else vad.empty(stream)):
            segment = vad.front if stream is None else vad.front_of(stream)
            segments.append((segment.start, np.array(segment.samples, copy=True)))
            if stream is None:
                vad.pop()
            else:
                vad.pop(stream)
        return segments

    def assert_segments_equal(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for (start, samples), (expected_start, expected_samples) in zip(
            actual, expected
        ):
            self.assertEqual(start, expected_start)
            np.testing.assert_array_equal(samples, expected_samples)

    def test_shared_streams_match_independent_detectors(self):
        samples = self.audio()
        for family in ("silero_vad", "ten_vad"):
            with self.subTest(family=family):
                config = self.config(family)
                size = getattr(config, family).window_size
                inputs = [
                    samples,
                    np.concatenate((np.zeros(16000, dtype=np.float32), samples)),
                ]
                expected = []
                for audio in inputs:
                    vad = sherpa_onnx.VoiceActivityDetector(config)
                    for i in range(0, len(audio), size):
                        vad.accept_waveform(audio[i : i + size])
                    vad.flush()
                    expected.append(self.drain(vad))
                self.assertTrue(expected[0])

                shared = sherpa_onnx.VoiceActivityDetector(config)
                streams = [shared.create_stream(), shared.create_stream()]

                def process(index):
                    stream = streams[index]
                    audio = inputs[index]
                    for i in range(0, len(audio), size):
                        stream.accept_waveform(16000, audio[i : i + size])
                        while shared.is_ready(stream):
                            shared.process(stream)
                    stream.input_finished()
                    shared.flush(stream)
                    return self.drain(shared, stream)

                for _ in range(2):
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        actual = list(pool.map(process, range(2)))
                    for i in range(2):
                        self.assert_segments_equal(actual[i], expected[i])
                        shared.reset(streams[i])
                    self.assertTrue(shared.empty())

    def test_rejects_invalid_streams(self):
        config = self.config("silero_vad")
        vad = sherpa_onnx.VoiceActivityDetector(config)
        other = sherpa_onnx.VoiceActivityDetector(config)
        invalid = [None, other.create_stream()]
        methods = [
            vad.is_ready,
            vad.process,
            vad.empty,
            vad.pop,
            vad.clear,
            vad.front_of,
            vad.is_speech_detected,
            vad.current_segment_of,
            vad.reset,
            vad.flush,
        ]
        for stream in invalid:
            for method in methods:
                with self.subTest(method=method.__name__, stream=stream):
                    with self.assertRaises(ValueError):
                        method(stream)

    def test_input_finished_drains_resampler(self):
        config = self.config("silero_vad")
        size = sherpa_onnx.VadModel.create(config).window_size()
        vad = sherpa_onnx.VoiceActivityDetector(config)
        stream = vad.create_stream()
        stream.accept_waveform(48000, np.zeros(3 * size, dtype=np.float32))
        self.assertFalse(vad.is_ready(stream))
        stream.input_finished()
        stream.input_finished()
        self.assertTrue(vad.is_ready(stream))
        vad.process(stream)
        self.assertFalse(vad.is_ready(stream))
        vad.flush(stream)  # Explicit input_finished() followed by flush is valid.
        vad.flush(stream)
        self.assertFalse(vad.is_ready(stream))
        stream.accept_waveform(48000, np.zeros(3 * size, dtype=np.float32))
        self.assertFalse(vad.is_ready(stream))
        vad.reset(stream)
        stream.accept_waveform(48000, np.zeros(3 * size, dtype=np.float32))
        stream.input_finished()
        self.assertTrue(vad.is_ready(stream))

    def test_empty_segment_access(self):
        config = self.config("silero_vad")
        for use_stream in (False, True):
            with self.subTest(stream=use_stream):
                vad = sherpa_onnx.VoiceActivityDetector(config)
                stream = vad.create_stream() if use_stream else None
                args = (stream,) if use_stream else ()
                for operation in ("pop", "clear", "flush", "reset"):
                    getattr(vad, operation)(*args)
                    self.assertTrue(vad.empty(*args))
                    front = vad.front_of(stream) if use_stream else vad.front
                    current = (
                        vad.current_segment_of(stream)
                        if use_stream
                        else vad.current_segment
                    )
                    for segment in (front, current):
                        self.assertEqual(segment.start, -1)
                        self.assertEqual(len(segment.samples), 0)

    def test_segment_copies_survive_queue_changes(self):
        audio = self.audio()
        config = self.config("silero_vad")
        for use_stream in (False, True):
            for operation in ("pop", "clear", "reset"):
                with self.subTest(stream=use_stream, operation=operation):
                    vad = sherpa_onnx.VoiceActivityDetector(config)
                    stream = vad.create_stream() if use_stream else None
                    args = (stream,) if use_stream else ()
                    if use_stream:
                        stream.accept_waveform(16000, audio)
                    else:
                        vad.accept_waveform(audio)
                    vad.flush(*args)
                    self.assertFalse(vad.empty(*args))
                    segment = vad.front_of(stream) if use_stream else vad.front
                    start = segment.start
                    samples = segment.samples
                    expected = np.array(samples, copy=True)
                    self.assertGreater(len(samples), 0)
                    # Mutating a Python sample list cannot change the segment.
                    samples[0] = samples[0] + 1
                    np.testing.assert_array_equal(segment.samples, expected)
                    getattr(vad, operation)(*args)
                    del args, stream, vad
                    self.assertEqual(segment.start, start)
                    np.testing.assert_array_equal(segment.samples, expected)
                    retained_samples = segment.samples
                    del segment
                    np.testing.assert_array_equal(retained_samples, expected)

    def test_repeated_stream_flush_does_not_duplicate_speech(self):
        vad = sherpa_onnx.VoiceActivityDetector(self.config("silero_vad"))
        audio = self.audio()

        def process(flush_count):
            stream = vad.create_stream()
            stream.accept_waveform(16000, audio)
            for _ in range(flush_count):
                vad.flush(stream)
            segments = self.drain(vad, stream)
            self.assertTrue(segments)
            vad.flush(stream)
            self.assertTrue(vad.empty(stream))
            return segments

        self.assert_segments_equal(process(3), process(1))

    def test_flush_finishes_stream(self):
        config = self.config("silero_vad")
        size = sherpa_onnx.VadModel.create(config).window_size()
        vad = sherpa_onnx.VoiceActivityDetector(config)
        stream = vad.create_stream()
        samples = np.zeros(3 * size, dtype=np.float32)
        stream.accept_waveform(48000, samples)
        vad.flush(stream)
        self.assertFalse(vad.is_ready(stream))
        vad.flush(stream)  # Finishing twice is harmless.
        stream.accept_waveform(48000, samples)
        self.assertFalse(vad.is_ready(stream))
        vad.reset(stream)
        stream.accept_waveform(48000, samples)
        stream.input_finished()
        self.assertTrue(vad.is_ready(stream))


if __name__ == "__main__":
    unittest.main()
