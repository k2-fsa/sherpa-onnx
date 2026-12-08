# sherpa-onnx/python/tests/test_offline_tts_callback.py
#
# Copyright (c)  2026  Xiaomi Corporation
#
# To run this single test, use
#
#  ctest --verbose -R  test_offline_tts_callback_py

import unittest
from pathlib import Path

import numpy as np
import sherpa_onnx

d = "/tmp/icefall-models"
# Please refer to
# https://k2-fsa.github.io/sherpa/onnx/tts/index.html
# to download pre-trained models for testing


class TestOfflineTtsCallback(unittest.TestCase):
    def test_kitten_callback(self):
        model_dir = f"{d}/kitten-micro-en-v0_8"
        lexicon = f"{d}/lexicon-en-us.txt"
        if not Path(model_dir).is_dir() or not Path(lexicon).is_file():
            print("skipping test_kitten_callback()")
            return

        config = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                kitten=sherpa_onnx.OfflineTtsKittenModelConfig(
                    model=f"{model_dir}/model.onnx",
                    voices=f"{model_dir}/voices.bin",
                    tokens=f"{model_dir}/tokens.txt",
                    lexicon=lexicon,
                ),
                num_threads=1,
            ),
        )
        tts = sherpa_onnx.OfflineTts(config)

        text = "Hello there. How are you today?"

        gen_config = sherpa_onnx.GenerationConfig()
        gen_config.sid = 0
        gen_config.speed = 1.0

        chunks = []
        progress = []

        def callback(samples: np.ndarray, p: float) -> int:
            chunks.append(samples.copy())
            progress.append(p)
            return 1

        audio = tts.generate(text, gen_config, callback)

        # Streaming callers (e.g., the Android TTS engine) only get audio
        # through the callback, so it must deliver all of it.
        self.assertGreater(len(chunks), 0)
        self.assertEqual(progress[-1], 1.0)
        np.testing.assert_array_equal(np.concatenate(chunks), audio.samples)


if __name__ == "__main__":
    unittest.main()
