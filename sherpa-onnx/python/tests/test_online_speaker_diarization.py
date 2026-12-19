import os
import unittest

import sherpa_onnx


@unittest.skipIf(
    sherpa_onnx.OnlineSpeakerDiarization is None, "Diarization is disabled"
)
class TestOnlineSpeakerDiarization(unittest.TestCase):
    def test_invalid_latency(self):
        config = sherpa_onnx.OnlineSpeakerDiarizationConfig(model=__file__)
        self.assertEqual(config.latency_ms, 1040)
        config.latency_ms = 321
        self.assertFalse(config.validate())
        with self.assertRaises(ValueError):
            sherpa_onnx.OnlineSpeakerDiarization(config)

    @unittest.skipUnless(
        os.environ.get("SHERPA_ONNX_NEMOTRON_MODEL"), "Set SHERPA_ONNX_NEMOTRON_MODEL"
    )
    def test_stream_lifecycle(self):
        config = sherpa_onnx.OnlineSpeakerDiarizationConfig(
            model=os.environ["SHERPA_ONNX_NEMOTRON_MODEL"], latency_ms=320
        )
        self.assertTrue(config.validate())
        diarizer = sherpa_onnx.OnlineSpeakerDiarization(config)
        stream = diarizer.create_stream()
        stream.accept_waveform(diarizer.sample_rate, [0.0] * 5119)
        self.assertFalse(diarizer.is_ready(stream))
        stream.accept_waveform(16000, [0.0, 0.0])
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
        self.assertAlmostEqual(first.frame_shift, 0.01)
        self.assertEqual(len(first.speaker_activity), 24)
        self.assertEqual(tail.start_frame, 24)
        self.assertEqual(len(tail.speaker_activity), 9)
        self.assertEqual(tail.speaker_activity[-1], 0)


if __name__ == "__main__":
    unittest.main()
