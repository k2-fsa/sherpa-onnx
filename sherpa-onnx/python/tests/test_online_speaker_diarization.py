# sherpa-onnx/python/tests/test_online_speaker_diarization.py
#
# Copyright (c)  2026  Xiaomi Corporation
# Copyright (c)  2026  Pingfeng Luo

import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import sherpa_onnx


@unittest.skipIf(
    sherpa_onnx.OnlineSpeakerDiarization is None, "Diarization is disabled"
)
class TestOnlineSpeakerDiarization(unittest.TestCase):
    def test_chunk_size(self):
        config = sherpa_onnx.OnlineSpeakerDiarizationConfig(model=__file__)
        self.assertEqual(config.chunk_size_ms, 0)
        for size in (0, 240, 480, 720, 27200):
            config.chunk_size_ms = size
            self.assertTrue(config.validate())
        config.chunk_size_ms = 320
        self.assertFalse(config.validate())
        with self.assertRaises(ValueError):
            sherpa_onnx.OnlineSpeakerDiarization(config)

    @unittest.skipUnless(
        os.environ.get("SHERPA_ONNX_NEMOTRON_MODEL"), "Set SHERPA_ONNX_NEMOTRON_MODEL"
    )
    def test_stream_lifecycle(self):
        config = sherpa_onnx.OnlineSpeakerDiarizationConfig(
            model=os.environ["SHERPA_ONNX_NEMOTRON_MODEL"], chunk_size_ms=240
        )
        self.assertTrue(config.validate())
        diarizer = sherpa_onnx.OnlineSpeakerDiarization(config)
        stream = diarizer.create_stream()
        self.assertIsInstance(stream, sherpa_onnx.OnlineStream)
        with self.assertRaises(ValueError):
            stream.accept_waveform(8000, [0.0])
        stream.accept_waveform(diarizer.sample_rate, [0.0] * 5159)
        with self.assertRaises(ValueError):
            stream.accept_waveform(diarizer.sample_rate, [0.0, float("nan")])
        self.assertFalse(diarizer.is_ready(stream))
        stream.accept_waveform(16000, [0.0])
        self.assertTrue(diarizer.is_ready(stream))
        diarizer.decode_stream(stream)
        first = diarizer.get_result(stream)
        stream.input_finished()
        self.assertTrue(diarizer.is_ready(stream))
        diarizer.decode_stream(stream)
        tail = diarizer.get_result(stream)
        self.assertFalse(diarizer.is_ready(stream))
        diarizer.reset(stream)
        self.assertEqual(diarizer.get_result(stream).speaker_activity, [])
        self.assertEqual(first.start_frame, 0)
        self.assertEqual(first.num_speaker_slots, 8)
        self.assertEqual(first.num_frames, 24)
        self.assertAlmostEqual(first.frame_shift, 0.01)
        self.assertEqual(len(first.speaker_activity), 24)
        self.assertEqual(tail.start_frame, 24)
        self.assertEqual(len(tail.speaker_activity), 9)
        self.assertEqual(tail.speaker_activity[-1], 0)

    @unittest.skipUnless(
        os.environ.get("SHERPA_ONNX_NEMOTRON_MODEL"), "Set SHERPA_ONNX_NEMOTRON_MODEL"
    )
    def test_reset_during_decode(self):
        config = sherpa_onnx.OnlineSpeakerDiarizationConfig(
            model=os.environ["SHERPA_ONNX_NEMOTRON_MODEL"], chunk_size_ms=240
        )
        diarizer = sherpa_onnx.OnlineSpeakerDiarization(config)
        stream = diarizer.create_stream()
        barrier = Barrier(2, timeout=10)

        def reset():
            barrier.wait()
            diarizer.reset(stream)

        with ThreadPoolExecutor(max_workers=1) as executor:
            for _ in range(5):
                stream.accept_waveform(diarizer.sample_rate, [0.0] * 5160)
                self.assertTrue(diarizer.is_ready(stream))
                pending = executor.submit(reset)
                barrier.wait()
                try:
                    diarizer.decode_stream(stream)
                except RuntimeError as error:
                    self.assertIn("not ready", str(error))
                pending.result()
                self.assertFalse(diarizer.is_ready(stream))
                self.assertEqual(diarizer.get_result(stream).num_frames, 0)


if __name__ == "__main__":
    unittest.main()
