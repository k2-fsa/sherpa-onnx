# sherpa-onnx/python/tests/test_speech_denoiser_voxlock.py
#
# Copyright (c)  2026  Xiaomi Corporation
#
# To run this single test, use
#
#  ctest --verbose -R  test_speech_denoiser_voxlock_py
#
# The model is from
# https://github.com/k2-fsa/sherpa-onnx/releases/tag/speech-enhancement-models
#
#  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/sherpa-onnx-voxlock-int8.tar.bz2
#  tar xvf sherpa-onnx-voxlock-int8.tar.bz2 -C /tmp

import unittest
import wave
from pathlib import Path
from typing import Tuple

import numpy as np
import sherpa_onnx

d = "/tmp/sherpa-onnx-voxlock-int8"


def read_wave(wave_filename: str) -> Tuple[np.ndarray, int]:
    """
    Args:
      wave_filename:
        Path to a wave file. It should be single channel and each sample should
        be 16-bit.
    Returns:
      Return a tuple containing:
       - A 1-D array of dtype np.float32 containing the samples, which are
       normalized to the range [-1, 1].
       - sample rate of the wave file
    """
    with wave.open(wave_filename) as f:
        assert f.getnchannels() == 1, f.getnchannels()
        assert f.getsampwidth() == 2, f.getsampwidth()  # it is in bytes
        samples = f.readframes(f.getnframes())
        samples_int16 = np.frombuffer(samples, dtype=np.int16)
        return samples_int16.astype(np.float32) / 32768, f.getframerate()


def make_model_config(voice_sample: str = ""):
    return sherpa_onnx.OfflineSpeechDenoiserModelConfig(
        voxlock=sherpa_onnx.OfflineSpeechDenoiserVoxLockModelConfig(
            enroll_model=f"{d}/enroll.onnx",
            chunk_model=f"{d}/chunk_int8.onnx",
            voice_sample=voice_sample,
        ),
        num_threads=1,
    )


def run_online(sd, samples: np.ndarray, sample_rate: int) -> np.ndarray:
    frame_shift = sd.frame_shift_in_samples
    output = []
    for offset in range(0, len(samples), frame_shift):
        chunk = samples[offset : offset + frame_shift]
        output.append(np.asarray(sd(chunk, sample_rate).samples, dtype=np.float32))
    output.append(np.asarray(sd.flush().samples, dtype=np.float32))
    return np.concatenate(output)


class TestSpeechDenoiserVoxLockVoiceSample(unittest.TestCase):
    def setUp(self):
        self.model_dir = Path(d)

    def _skip_if_no_model(self):
        if not (self.model_dir / "chunk_int8.onnx").is_file():
            self.skipTest(f"{d} does not exist - skip it")

    def test_offline_set_voice_sample(self):
        self._skip_if_no_model()
        voice_sample = f"{d}/test_wavs/en-voice-sample-f.wav"
        samples, sample_rate = read_wave(voice_sample)
        mixed, mixed_sample_rate = read_wave(f"{d}/test_wavs/en-combined.wav")

        expected = sherpa_onnx.OfflineSpeechDenoiser(
            sherpa_onnx.OfflineSpeechDenoiserConfig(
                model=make_model_config(voice_sample)
            )
        )(mixed, mixed_sample_rate)

        sd = sherpa_onnx.OfflineSpeechDenoiser(
            sherpa_onnx.OfflineSpeechDenoiserConfig(model=make_model_config())
        )
        self.assertTrue(sd.set_voice_sample(samples, sample_rate))

        # Setting the same clip as PCM samples is the same as passing
        # it as voice_sample in the config.
        actual = sd(mixed, mixed_sample_rate)
        self.assertEqual(actual.sample_rate, expected.sample_rate)
        np.testing.assert_allclose(actual.samples, expected.samples, atol=1e-5)

    def test_offline_set_voice_sample_rejects_short_clip(self):
        self._skip_if_no_model()
        samples, sample_rate = read_wave(f"{d}/test_wavs/en-voice-sample-f.wav")
        sd = sherpa_onnx.OfflineSpeechDenoiser(
            sherpa_onnx.OfflineSpeechDenoiserConfig(model=make_model_config())
        )
        self.assertTrue(sd.set_voice_sample(samples, sample_rate))
        # Shorter than voice_sample_seconds, so it is rejected and the
        # previous voice sample is kept.
        self.assertFalse(sd.set_voice_sample(samples[:sample_rate], sample_rate))
        self.assertFalse(
            sd.set_voice_sample(np.zeros(0, dtype=np.float32), sample_rate)
        )

    def test_online_set_voice_sample(self):
        self._skip_if_no_model()
        voice_sample = f"{d}/test_wavs/en-voice-sample-f.wav"
        samples, sample_rate = read_wave(voice_sample)
        mixed, mixed_sample_rate = read_wave(f"{d}/test_wavs/en-combined.wav")

        expected = run_online(
            sherpa_onnx.OnlineSpeechDenoiser(
                sherpa_onnx.OnlineSpeechDenoiserConfig(
                    model=make_model_config(voice_sample)
                )
            ),
            mixed,
            mixed_sample_rate,
        )

        sd = sherpa_onnx.OnlineSpeechDenoiser(
            sherpa_onnx.OnlineSpeechDenoiserConfig(model=make_model_config())
        )
        self.assertTrue(sd.set_voice_sample(samples, sample_rate))
        actual = run_online(sd, mixed, mixed_sample_rate)
        np.testing.assert_allclose(actual, expected, atol=1e-5)

        self.assertFalse(sd.set_voice_sample(samples[:sample_rate], sample_rate))


if __name__ == "__main__":
    unittest.main()
