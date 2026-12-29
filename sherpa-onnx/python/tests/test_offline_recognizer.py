# sherpa-onnx/python/tests/test_offline_recognizer.py
#
# Copyright (c)  2023  Xiaomi Corporation
#
# To run this single test, use
#
#  ctest --verbose -R  test_offline_recognizer_py

import tempfile
import unittest
import wave
from pathlib import Path
from typing import Tuple

import numpy as np
import sherpa_onnx

d = "/tmp/icefall-models"
# Please refer to
# https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-transducer/index.html
# and
# https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-paraformer/index.html
# to download pre-trained models for testing


def read_wave(wave_filename: str) -> Tuple[np.ndarray, int]:
    """
    Args:
      wave_filename:
        Path to a wave file. It should be single channel and each sample should
        be 16-bit. Its sample rate does not need to be 16kHz.
    Returns:
      Return a tuple containing:
       - A 1-D array of dtype np.float32 containing the samples, which are
       normalized to the range [-1, 1].
       - sample rate of the wave file
    """

    with wave.open(wave_filename) as f:
        assert f.getnchannels() == 1, f.getnchannels()
        assert f.getsampwidth() == 2, f.getsampwidth()  # it is in bytes
        num_samples = f.getnframes()
        samples = f.readframes(num_samples)
        samples_int16 = np.frombuffer(samples, dtype=np.int16)
        samples_float32 = samples_int16.astype(np.float32)

        samples_float32 = samples_float32 / 32768
        return samples_float32, f.getframerate()


class TestOfflineRecognizer(unittest.TestCase):
    def test_tiny_asr(self):
        encoder = f"{d}/sherpa-onnx-tiny-asr-zapformer-ko-int8/encoder.int8.onnx"
        decoder = f"{d}/sherpa-onnx-tiny-asr-zapformer-ko-int8/decoder.int8.onnx"
        joiner = f"{d}/sherpa-onnx-tiny-asr-zapformer-ko-int8/joiner.int8.onnx"

        tokens = f"{d}/sherpa-onnx-tiny-asr-zapformer-ko-int8/tokens.txt"
        wave0 = f"{d}/sherpa-onnx-tiny-asr-zapformer-ko-int8/test_wavs/0.wav"

        if not Path(encoder).is_file():
            print("skipping test_tiny_asr()")
            return

        recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=encoder,
            decoder=decoder,
            joiner=joiner,
            tokens=tokens,
            num_threads=1,
            provider="cpu",
        )

        samples, sample_rate = read_wave(wave0)
        streams = [recognizer.create_stream() for _ in range(3)]
        for stream, audio in zip(streams, (samples, samples[:800], samples)):
            stream.accept_waveform(sample_rate, audio)
        recognizer.decode_streams(streams)
        first, short, last = [s.result for s in streams]
        self.assertTrue(first.text)
        self.assertEqual(first.text, last.text)
        self.assertEqual(len(first.tokens), len(first.timestamps))
        self.assertEqual(len(first.tokens), len(first.durations))
        self.assertFalse(short.text)

    def test_tiny_asr_zipformer(self):
        try:
            import onnx
        except ImportError:
            self.skipTest("onnx is required to create the test models")

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tokens = f"{tmp.name}/tokens.txt"
        Path(tokens).write_text("<blk> 0\na 1\n", encoding="utf-8")

        def save(graph, **metadata):
            model = onnx.parser.parse_model(
                '<ir_version: 8, opset_import: ["": 17]>' + graph
            )
            onnx.helper.set_model_props(model, metadata)
            onnx.save(model, f"{tmp.name}/{model.graph.name}.onnx")

        def check(short_text, timestamps, durations):
            recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=f"{tmp.name}/encoder.onnx",
                decoder=f"{tmp.name}/decoder.onnx",
                joiner=f"{tmp.name}/joiner.onnx",
                tokens=tokens,
            )

            streams = [recognizer.create_stream() for _ in range(4)]
            for stream, size in zip(streams, (3200, 8000) * 2):
                stream.accept_waveform(16000, np.zeros(size, dtype=np.float32))
            recognizer.decode_streams(streams[:2])
            for batch, single in zip(streams[:2], streams[2:]):
                recognizer.decode_stream(single)
                self.assertEqual(batch.result.text, single.result.text)
                self.assertEqual(batch.result.timestamps, single.result.timestamps)
                self.assertEqual(batch.result.durations, single.result.durations)

            short, long = streams[0].result, streams[1].result
            self.assertEqual(short.text, short_text)
            self.assertEqual(long.text, "a" * len(timestamps))
            np.testing.assert_allclose(long.timestamps, timestamps)
            np.testing.assert_allclose(long.durations, durations)

        # Require unpadded input. The two clips give one and three frames.
        save(
            """encoder (float[1,T,80] x, int64[1] lengths)
               => (float[1,T,80] x, int64[1] n) <int64[1] stride = {16}> {
                n = Div(lengths, stride)
            }""",
            model_type="tiny_asr",
        )

        # Recurrent TDT emits "a" twice before the state selects blank.
        save(
            """decoder (int64[1,2] y, float[1,2,1] state)
               => (float[1,2] out, float[1,2,1] next_state)
               <float[1,2,1] step = {1,0}> {
                next_state = Add(state, step)
                out = Flatten(next_state)
            }""",
            context_size="2",
            vocab_size="2",
        )
        save(
            """joiner (float[1,80] x, float[1,2] y) => (float[1,4] logits)
               <float[1,2] bias = {0,2.5}, float[1,2] duration = {0,1}> {
                scores = Add(y, bias)
                logits = Concat <axis = 1> (scores, duration)
            }""",
            num_durations="2",
        )
        check("a", [0, 0.04], [0.04, 0.04])

        # RNN-T emits at most three tokens per frame and has no durations.
        save(
            """decoder (int64[1,2] y) => (float[1,2] out) {
                out = Constant <value = float[1,2] {0,1}> ()
            }""",
            context_size="2",
            vocab_size="2",
        )
        save(
            """joiner (float[1,80] x, float[1,2] y) => (float[1,2] logits) {
                logits = Identity(y)
            }"""
        )
        check("aaa", [0] * 3 + [0.04] * 3 + [0.08] * 3, [])

    def test_transducer_single_file(self):
        for use_int8 in [True, False]:
            if use_int8:
                encoder = f"{d}/sherpa-onnx-zipformer-en-2023-04-01/encoder-epoch-99-avg-1.int8.onnx"
                decoder = f"{d}/sherpa-onnx-zipformer-en-2023-04-01/decoder-epoch-99-avg-1.onnx"
                joiner = f"{d}/sherpa-onnx-zipformer-en-2023-04-01/joiner-epoch-99-avg-1.int8.onnx"
            else:
                encoder = f"{d}/sherpa-onnx-zipformer-en-2023-04-01/encoder-epoch-99-avg-1.onnx"
                decoder = f"{d}/sherpa-onnx-zipformer-en-2023-04-01/decoder-epoch-99-avg-1.onnx"
                joiner = f"{d}/sherpa-onnx-zipformer-en-2023-04-01/joiner-epoch-99-avg-1.onnx"

            tokens = f"{d}/sherpa-onnx-zipformer-en-2023-04-01/tokens.txt"
            wave0 = f"{d}/sherpa-onnx-zipformer-en-2023-04-01/test_wavs/0.wav"

            if not Path(encoder).is_file():
                print("skipping test_transducer_single_file()")
                return

            recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=encoder,
                decoder=decoder,
                joiner=joiner,
                tokens=tokens,
                num_threads=1,
                provider="cpu",
            )

            s = recognizer.create_stream()
            samples, sample_rate = read_wave(wave0)
            s.accept_waveform(sample_rate, samples)
            recognizer.decode_stream(s)
            print(s.result.text)

    def test_transducer_multiple_files(self):
        for use_int8 in [True, False]:
            if use_int8:
                encoder = f"{d}/sherpa-onnx-zipformer-en-2023-04-01/encoder-epoch-99-avg-1.int8.onnx"
                decoder = f"{d}/sherpa-onnx-zipformer-en-2023-04-01/decoder-epoch-99-avg-1.onnx"
                joiner = f"{d}/sherpa-onnx-zipformer-en-2023-04-01/joiner-epoch-99-avg-1.int8.onnx"
            else:
                encoder = f"{d}/sherpa-onnx-zipformer-en-2023-04-01/encoder-epoch-99-avg-1.onnx"
                decoder = f"{d}/sherpa-onnx-zipformer-en-2023-04-01/decoder-epoch-99-avg-1.onnx"
                joiner = f"{d}/sherpa-onnx-zipformer-en-2023-04-01/joiner-epoch-99-avg-1.onnx"

            tokens = f"{d}/sherpa-onnx-zipformer-en-2023-04-01/tokens.txt"
            wave0 = f"{d}/sherpa-onnx-zipformer-en-2023-04-01/test_wavs/0.wav"
            wave1 = f"{d}/sherpa-onnx-zipformer-en-2023-04-01/test_wavs/1.wav"
            wave2 = f"{d}/sherpa-onnx-zipformer-en-2023-04-01/test_wavs/8k.wav"

            if not Path(encoder).is_file():
                print("skipping test_transducer_multiple_files()")
                return

            recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=encoder,
                decoder=decoder,
                joiner=joiner,
                tokens=tokens,
                num_threads=1,
                provider="cpu",
            )

            s0 = recognizer.create_stream()
            samples0, sample_rate0 = read_wave(wave0)
            s0.accept_waveform(sample_rate0, samples0)

            s1 = recognizer.create_stream()
            samples1, sample_rate1 = read_wave(wave1)
            s1.accept_waveform(sample_rate1, samples1)

            s2 = recognizer.create_stream()
            samples2, sample_rate2 = read_wave(wave2)
            s2.accept_waveform(sample_rate2, samples2)

            recognizer.decode_streams([s0, s1, s2])
            print(s0.result.text)
            print(s1.result.text)
            print(s2.result.text)

    def test_paraformer_single_file(self):
        model = f"{d}/sherpa-onnx-paraformer-zh-2023-09-14/model.int8.onnx"

        tokens = f"{d}/sherpa-onnx-paraformer-zh-2023-09-14/tokens.txt"
        wave0 = f"{d}/sherpa-onnx-paraformer-zh-2023-09-14/test_wavs/0.wav"

        if not Path(model).is_file():
            print("skipping test_paraformer_single_file()")
            return

        recognizer = sherpa_onnx.OfflineRecognizer.from_paraformer(
            paraformer=model,
            tokens=tokens,
            num_threads=1,
            provider="cpu",
        )

        s = recognizer.create_stream()
        samples, sample_rate = read_wave(wave0)
        s.accept_waveform(sample_rate, samples)
        recognizer.decode_stream(s)
        print(s.result.text)

    def test_paraformer_multiple_files(self):
        model = f"{d}/sherpa-onnx-paraformer-zh-2023-09-14/model.int8.onnx"

        tokens = f"{d}/sherpa-onnx-paraformer-zh-2023-09-14/tokens.txt"
        wave0 = f"{d}/sherpa-onnx-paraformer-zh-2023-09-14/test_wavs/0.wav"
        wave1 = f"{d}/sherpa-onnx-paraformer-zh-2023-09-14/test_wavs/1.wav"
        wave2 = f"{d}/sherpa-onnx-paraformer-zh-2023-09-14/test_wavs/2.wav"
        wave3 = f"{d}/sherpa-onnx-paraformer-zh-2023-09-14/test_wavs/8k.wav"

        if not Path(model).is_file():
            print("skipping test_paraformer_multiple_files()")
            return

        recognizer = sherpa_onnx.OfflineRecognizer.from_paraformer(
            paraformer=model,
            tokens=tokens,
            num_threads=1,
            provider="cpu",
        )

        s0 = recognizer.create_stream()
        samples0, sample_rate0 = read_wave(wave0)
        s0.accept_waveform(sample_rate0, samples0)

        s1 = recognizer.create_stream()
        samples1, sample_rate1 = read_wave(wave1)
        s1.accept_waveform(sample_rate1, samples1)

        s2 = recognizer.create_stream()
        samples2, sample_rate2 = read_wave(wave2)
        s2.accept_waveform(sample_rate2, samples2)

        s3 = recognizer.create_stream()
        samples3, sample_rate3 = read_wave(wave3)
        s3.accept_waveform(sample_rate3, samples3)

        recognizer.decode_streams([s0, s1, s2, s3])
        print(s0.result.text)
        print(s1.result.text)
        print(s2.result.text)
        print(s3.result.text)

    def test_nemo_ctc_single_file(self):
        for use_int8 in [True, False]:
            if use_int8:
                model = f"{d}/sherpa-onnx-nemo-ctc-en-citrinet-512/model.int8.onnx"
            else:
                model = f"{d}/sherpa-onnx-nemo-ctc-en-citrinet-512/model.onnx"

            tokens = f"{d}/sherpa-onnx-nemo-ctc-en-citrinet-512/tokens.txt"
            wave0 = f"{d}/sherpa-onnx-nemo-ctc-en-citrinet-512/test_wavs/0.wav"

            if not Path(model).is_file():
                print("skipping test_nemo_ctc_single_file()")
                return

            recognizer = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
                model=model,
                tokens=tokens,
                num_threads=1,
                provider="cpu",
            )

            s = recognizer.create_stream()
            samples, sample_rate = read_wave(wave0)
            s.accept_waveform(sample_rate, samples)
            recognizer.decode_stream(s)
            print(s.result.text)

    def test_nemo_ctc_multiple_files(self):
        for use_int8 in [True, False]:
            if use_int8:
                model = f"{d}/sherpa-onnx-nemo-ctc-en-citrinet-512/model.int8.onnx"
            else:
                model = f"{d}/sherpa-onnx-nemo-ctc-en-citrinet-512/model.onnx"

            tokens = f"{d}/sherpa-onnx-nemo-ctc-en-citrinet-512/tokens.txt"
            wave0 = f"{d}/sherpa-onnx-nemo-ctc-en-citrinet-512/test_wavs/0.wav"
            wave1 = f"{d}/sherpa-onnx-nemo-ctc-en-citrinet-512/test_wavs/1.wav"
            wave2 = f"{d}/sherpa-onnx-nemo-ctc-en-citrinet-512/test_wavs/8k.wav"

            if not Path(model).is_file():
                print("skipping test_nemo_ctc_multiple_files()")
                return

            recognizer = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
                model=model,
                tokens=tokens,
                num_threads=1,
                provider="cpu",
            )

            s0 = recognizer.create_stream()
            samples0, sample_rate0 = read_wave(wave0)
            s0.accept_waveform(sample_rate0, samples0)

            s1 = recognizer.create_stream()
            samples1, sample_rate1 = read_wave(wave1)
            s1.accept_waveform(sample_rate1, samples1)

            s2 = recognizer.create_stream()
            samples2, sample_rate2 = read_wave(wave2)
            s2.accept_waveform(sample_rate2, samples2)

            recognizer.decode_streams([s0, s1, s2])
            print(s0.result.text)
            print(s1.result.text)
            print(s2.result.text)

    def _test_wenet_ctc(self):
        models = [
            "sherpa-onnx-zh-wenet-aishell",
            "sherpa-onnx-zh-wenet-aishell2",
            "sherpa-onnx-zh-wenet-wenetspeech",
            "sherpa-onnx-zh-wenet-multi-cn",
            "sherpa-onnx-en-wenet-librispeech",
            "sherpa-onnx-en-wenet-gigaspeech",
        ]
        for m in models:
            for use_int8 in [True, False]:
                name = "model.int8.onnx" if use_int8 else "model.onnx"
                model = f"{d}/{m}/{name}"
                tokens = f"{d}/{m}/tokens.txt"

                wave0 = f"{d}/{m}/test_wavs/0.wav"
                wave1 = f"{d}/{m}/test_wavs/1.wav"
                wave2 = f"{d}/{m}/test_wavs/8k.wav"

                if not Path(model).is_file():
                    print("skipping test_wenet_ctc()")
                    return

                recognizer = sherpa_onnx.OfflineRecognizer.from_wenet_ctc(
                    model=model,
                    tokens=tokens,
                    num_threads=1,
                    provider="cpu",
                )

                s0 = recognizer.create_stream()
                samples0, sample_rate0 = read_wave(wave0)
                s0.accept_waveform(sample_rate0, samples0)

                s1 = recognizer.create_stream()
                samples1, sample_rate1 = read_wave(wave1)
                s1.accept_waveform(sample_rate1, samples1)

                s2 = recognizer.create_stream()
                samples2, sample_rate2 = read_wave(wave2)
                s2.accept_waveform(sample_rate2, samples2)

                recognizer.decode_streams([s0, s1, s2])
                print(s0.result.text)
                print(s1.result.text)
                print(s2.result.text)


if __name__ == "__main__":
    unittest.main()
