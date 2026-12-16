# sherpa-onnx/python/tests/test_nomo_pvad.py
#
# To run this single test, use
#
#  ctest --verbose -R  test_nomo_pvad_py

import unittest
from pathlib import Path

import numpy as np
import sherpa_onnx

# Put nomo-pvad.onnx exported by scripts/nomo-pvad/export-onnx.py
# in this folder. The model is 72 MB, so the tests that need it are skipped
# when it is absent.
d = "/tmp/sherpa-test-data/nomo-pvad"
model = f"{d}/nomo-pvad.onnx"


class TestNomoPvadModelConfig(unittest.TestCase):
    def test_default_values(self):
        config = sherpa_onnx.NomoPvadModelConfig()
        assert config.model == ""
        assert len(config.speaker_embedding) == 0
        assert config.speaker_embedding_file == ""
        assert abs(config.threshold - 0.7) < 1e-6
        assert abs(config.min_silence_duration - 0.5) < 1e-6
        assert abs(config.min_speech_duration - 0.25) < 1e-6
        assert abs(config.max_speech_duration - 20) < 1e-6
        assert config.neg_threshold < 0

    def test_str(self):
        config = sherpa_onnx.NomoPvadModelConfig(
            model="./nomo-pvad.onnx",
            speaker_embedding=[0.5] * 192,
            threshold=0.75,
        )
        s = str(config)
        assert "./nomo-pvad.onnx" in s, s
        assert "speaker_embedding_size=192" in s, s
        assert "threshold=0.75" in s, s

    def test_validate(self):
        config = sherpa_onnx.NomoPvadModelConfig()
        assert not config.validate()

        config.speaker_embedding = [0.5] * 192
        # The model file does not exist.
        config.model = "./no-such-file.onnx"
        assert not config.validate()

    def test_vad_model_config_has_nomo_pvad(self):
        config = sherpa_onnx.VadModelConfig()
        assert isinstance(config.nomo_pvad, sherpa_onnx.NomoPvadModelConfig)
        assert config.nomo_pvad.model == ""

        config.nomo_pvad = sherpa_onnx.NomoPvadModelConfig(
            model="./nomo-pvad.onnx", speaker_embedding=[0.5] * 192
        )
        assert config.nomo_pvad.model == "./nomo-pvad.onnx"
        assert "nomo_pvad" in str(config)

    def test_legacy_positional_constructor(self):
        """Adding nomo_pvad must not break the old 6-argument constructor."""
        silero = sherpa_onnx.SileroVadModelConfig()
        silero.model = "silero_vad.onnx"
        ten = sherpa_onnx.TenVadModelConfig()
        ten.model = "ten-vad.onnx"

        config = sherpa_onnx.VadModelConfig(silero, ten, 16000, 1, "cpu", False)
        assert config.silero_vad.model == "silero_vad.onnx"
        assert config.ten_vad.model == "ten-vad.onnx"
        assert config.sample_rate == 16000
        assert config.num_threads == 1
        assert config.provider == "cpu"
        assert not config.debug
        assert config.nomo_pvad.model == ""

        config2 = sherpa_onnx.VadModelConfig(
            silero_vad=silero, ten_vad=ten, sample_rate=8000, debug=True
        )
        assert config2.sample_rate == 8000
        assert config2.debug
        assert config2.nomo_pvad.model == ""

    def test_constructor_with_nomo_pvad(self):
        silero = sherpa_onnx.SileroVadModelConfig()
        ten = sherpa_onnx.TenVadModelConfig()
        nomo = sherpa_onnx.NomoPvadModelConfig(
            model="./nomo-pvad.onnx", speaker_embedding=[1.0] * 192
        )

        config = sherpa_onnx.VadModelConfig(silero, ten, nomo, 16000, 1, "cpu", False)
        assert config.nomo_pvad.model == "./nomo-pvad.onnx"
        assert config.sample_rate == 16000

    def test_firered_and_keyword_constructors(self):
        fire = sherpa_onnx.FireRedVadModelConfig(model="fire_red_vad.onnx")
        config = sherpa_onnx.VadModelConfig(
            sherpa_onnx.SileroVadModelConfig(),
            sherpa_onnx.TenVadModelConfig(),
            fire,
            16000,
            1,
            "cpu",
            False,
        )
        self.assertEqual(config.fire_red_vad.model, fire.model)
        self.assertEqual(config.nomo_pvad.model, "")
        nomo = sherpa_onnx.NomoPvadModelConfig(
            model="nomo.onnx", speaker_embedding_file="voice.txt"
        )
        config = sherpa_onnx.VadModelConfig(nomo_pvad=nomo)
        self.assertEqual(config.nomo_pvad.speaker_embedding_file, "voice.txt")
        self.assertEqual(config.fire_red_vad.model, "")


@unittest.skipUnless(Path(model).is_file(), f"Missing NOMO-PVAD model: {model}")
class TestNomoPvadModel(unittest.TestCase):
    def test_interleaved_streams_and_reset(self):
        config = sherpa_onnx.VadModelConfig(
            nomo_pvad=sherpa_onnx.NomoPvadModelConfig(
                model=model, speaker_embedding=[1.0] * 192
            )
        )
        vad = sherpa_onnx.VoiceActivityDetector(config)
        self.assertEqual(vad.sample_rate, 16000)
        a, b = vad.create_stream(), vad.create_stream()
        samples = np.zeros(2560, dtype=np.float32)
        a.accept_waveform(16000, samples[:512])
        b.accept_waveform(16000, samples)
        self.assertFalse(vad.is_ready(a))
        self.assertTrue(vad.is_ready(b))
        vad.reset(a)
        self.assertTrue(vad.is_ready(b))
        vad.process(b)
        a.accept_waveform(16000, samples[512:])
        self.assertFalse(vad.is_ready(a))
        vad.flush(a)
        vad.flush(b)
        self.assertTrue(vad.empty(a))
        self.assertTrue(vad.empty(b))

    def test_model_meta_data(self):
        config = sherpa_onnx.VadModelConfig()
        config.nomo_pvad.model = model
        config.nomo_pvad.speaker_embedding = [1.0] * 192
        config.nomo_pvad.threshold = 0.7
        config.sample_rate = 16000

        v = sherpa_onnx.VadModel.create(config)
        assert v.window_size() == 2560, v.window_size()
        assert v.min_speech_duration_samples() == 4000
        assert v.min_silence_duration_samples() == 8000

    def test_wrong_embedding_dimension_raises(self):
        """An invalid embedding must raise instead of terminating the process."""
        config = sherpa_onnx.VadModelConfig()
        config.nomo_pvad.model = model
        config.nomo_pvad.speaker_embedding = [1.0] * 100
        config.sample_rate = 16000

        with self.assertRaises(Exception):
            sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=60)

    def test_digital_silence_has_no_speech(self):
        config = sherpa_onnx.VadModelConfig()
        config.nomo_pvad.model = model
        config.nomo_pvad.speaker_embedding = [1.0] * 192
        config.nomo_pvad.threshold = 0.7
        config.sample_rate = 16000

        vad = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=60)

        samples = np.zeros(16000 * 3, dtype=np.float32)
        window = 512
        for i in range(0, len(samples), window):
            vad.accept_waveform(samples[i : i + window])

        vad.flush()
        assert vad.empty(), "silence must not produce any speech segment"


if __name__ == "__main__":
    unittest.main()
