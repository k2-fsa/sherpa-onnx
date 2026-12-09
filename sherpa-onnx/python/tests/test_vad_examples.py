# Copyright (c) 2026 Xiaomi Corporation
#
# Run .github/scripts/test-python-vad.sh to download the fixtures and run these
# file-based tests against the installed package (or set PYTHONPATH to a local
# build). Running this file directly also exercises microphone examples through
# WAV replay; these local-only checks are not selected by the CI script.

import contextlib
import io
import os
import runpy
import sys
import tempfile
import types
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

# Load the native extension before patch.dict restores sys.modules after each
# example; reimporting a removed pybind11 module can register its types twice.
import sherpa_onnx
import soundfile as sf


class TestVadExamples(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = Path(
            os.environ.get("SHERPA_ONNX_VAD_TEST_DATA", "/tmp/sherpa-test-data/vad")
        )
        cls.model = data / "silero_vad.onnx"
        cls.audio = data / "lei-jun-test.wav"
        # Missing fixtures must fail CI rather than silently skip the examples.
        if not cls.model.is_file() or not cls.audio.is_file():
            raise FileNotFoundError(f"Missing VAD example fixtures in {data}")
        cls.samples, cls.sample_rate = sf.read(
            cls.audio, dtype="float32", always_2d=True
        )
        cls.samples = np.ascontiguousarray(cls.samples[:, 0])
        if cls.sample_rate != 16000:
            raise ValueError("The test fixture must be 16 kHz")
        cls.examples = Path(__file__).resolve().parents[3] / "python-api-examples"

    def check_example(self, microphone, samples=None, input_sample_rate=16000):
        if samples is None:
            samples = self.samples
        name = "vad-remove-non-speech-segments"
        if not microphone:
            name += "-from-file"
        script = self.examples / f"{name}.py"
        argv = [str(script), "--silero-vad-model", str(self.model)]
        written = set()
        real_write = sf.write
        with tempfile.TemporaryDirectory(prefix="sherpa-vad-example-") as tmp:
            tmp = Path(tmp)
            output = tmp / "speech.wav"
            if not microphone:
                input_file = tmp / "input.wav"
                real_write(input_file, samples, input_sample_rate)
                argv += [str(input_file), str(output)]

            def write(filename, samples, samplerate, **kwargs):
                kind = "all" if str(filename).endswith("-all.wav") else "speech"
                written.add(kind)
                self.assertEqual(samplerate, self.sample_rate)
                real_write(tmp / f"{kind}.wav", samples, samplerate, **kwargs)

            class ReplayInputStream:
                def __init__(self, channels, dtype, samplerate):
                    self.position = 0
                    if (channels, dtype, samplerate) != (1, "float32", 16000):
                        raise ValueError("Unexpected microphone format")

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def read(self, count):
                    if self.position == len(samples):
                        raise KeyboardInterrupt
                    chunk = samples[self.position : self.position + count]
                    self.position += len(chunk)
                    return chunk.reshape(-1, 1), False

            # Exercise the real microphone example, including Ctrl+C handling,
            # without requiring sounddevice, PortAudio, or an audio device.
            sounddevice = types.ModuleType("sounddevice")
            sounddevice.query_devices = lambda: [{"name": "WAV replay"}]
            sounddevice.default = types.SimpleNamespace(device=(0, 0))
            sounddevice.InputStream = ReplayInputStream
            with (
                patch.dict(sys.modules, {"sounddevice": sounddevice}),
                patch.object(sys, "argv", argv),
                patch.object(sf, "write", side_effect=write),
            ):
                runpy.run_path(str(script), run_name="__main__")

            self.assertIn("speech", written)
            if microphone:
                self.assertIn("all", written)
            # Smoke-test the real output files. Before/after equivalence is
            # checked locally, not in CI.
            for kind in written:
                info = sf.info(tmp / f"{kind}.wav")
                self.assertEqual(info.samplerate, self.sample_rate)
                self.assertEqual(info.channels, 1)
                self.assertGreater(info.frames, 0)
                self.assertLessEqual(
                    info.duration,
                    len(samples) / input_sample_rate + 1 / self.sample_rate,
                )
                print(
                    f"{name}: {kind}.wav: {info.frames} samples, {info.duration:.3f}s"
                )

    def test_file_example(self):
        self.check_example(microphone=False)

    def test_file_example_48khz(self):
        # Repeat each sample three times to make a 48 kHz input with the same
        # duration, without adding a resampling dependency to the smoke test.
        self.check_example(
            microphone=False,
            samples=np.repeat(self.samples, 3),
            input_sample_rate=48000,
        )

    def test_microphone_example(self):
        self.check_example(microphone=True)

    def test_microphone_interrupt_during_speech(self):
        # Find a prefix ending in the first detected speech segment. Replaying
        # only this prefix makes Ctrl+C arrive before any segment is finalized.
        # The example must flush to produce a non-empty speech WAV.
        config = sherpa_onnx.VadModelConfig()
        config.silero_vad.model = str(self.model)
        config.sample_rate = self.sample_rate
        vad = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=30)
        stream = vad.create_stream()
        size = int(0.1 * self.sample_rate)
        for start in range(0, len(self.samples), size):
            end = min(start + size, len(self.samples))
            stream.accept_waveform(self.sample_rate, self.samples[start:end])
            while vad.is_ready(stream):
                vad.process(stream)
            if vad.is_speech_detected(stream):
                self.assertTrue(vad.empty(stream))
                self.check_example(microphone=True, samples=self.samples[:end])
                return
        self.fail("The fixture must contain speech to test interruption")

    def check_pipeline(self, name):
        # Run the actual example with real VAD inference. Only audio devices,
        # ASR/embedding models, and the remote service are replaced.
        delivered = []
        samples = self.samples
        test = self

        class ConsumerStream:
            def accept_waveform(self, sample_rate, waveform):
                test.assertEqual(sample_rate, 16000)
                test.assertGreater(len(waveform), 0)
                delivered.append(len(waveform))
                self.result = types.SimpleNamespace(text="test speech")

            def input_finished(self):
                pass

        consumer = types.SimpleNamespace(
            dim=3,
            create_stream=ConsumerStream,
            decode_stream=lambda stream: None,
            compute=lambda stream: np.ones(3, dtype=np.float32),
        )

        class Replay:
            def __init__(self, *args, **kwargs):
                self.position = 0

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self, count):
                if self.position == len(samples):
                    raise KeyboardInterrupt
                chunk = samples[self.position : self.position + count]
                self.position += len(chunk)
                return chunk.reshape(-1, 1), False

        class AlsaReplay(Replay):
            def read(self, count):
                return super().read(count)[0].reshape(-1)

        def save(filename, audio, samplerate, **kwargs):
            self.assertEqual(samplerate, 16000)
            self.assertGreater(len(audio), 0)
            delivered.append(len(audio))

        sounddevice = types.ModuleType("sounddevice")
        sounddevice.query_devices = lambda: [{"name": "WAV replay"}]
        sounddevice.default = types.SimpleNamespace(device=[0, 0])
        sounddevice.InputStream = Replay
        # The remote client is stubbed before use; no requests dependency or
        # network access is needed for this example's VAD smoke test.
        requests = types.ModuleType("requests")
        with (
            tempfile.TemporaryDirectory(prefix="sherpa-vad-pipeline-") as tmp,
            patch.dict(sys.modules, {"sounddevice": sounddevice, "requests": requests}),
            patch.object(sherpa_onnx, "Alsa", AlsaReplay, create=True),
            patch.object(sherpa_onnx, "write_wave", side_effect=save),
            patch.object(sf, "write", side_effect=save),
            patch.dict(os.environ, {"SHERPA_ONNX_MIC_SAMPLE_RATE": "16000"}),
        ):
            source = Path(tmp) / "input.wav"
            source.touch()
            args = types.SimpleNamespace(
                silero_vad_model=str(self.model),
                ten_vad_model="",
                tokens=str(self.model),
                sample_rate=16000,
                num_threads=1,
                device_name="WAV replay",
                threshold=0.5,
                sound_file=str(source),
                funasr_nano_encoder_adaptor="",
                qwen3_asr_conv_frontend="",
                max_duration_seconds=0,
                num_workers=1,
                api_key="test",
                resource_id="test",
                enable_itn=True,
                enable_punc=True,
                query_interval=0,
                query_timeout=1,
            )
            module = runpy.run_path(str(self.examples / name))
            main = module["main"]
            scope = main.__globals__
            scope.update(
                get_args=lambda: args,
                create_recognizer=lambda args: consumer,
                load_speaker_embedding_model=lambda args: consumer,
                load_speaker_file=lambda args: {},
            )
            if name.startswith("simulate-streaming"):
                # Supply all captured chunks without starting a real device.
                # Once the queue is drained, Ctrl+C exercises finalization.
                class ReplayQueue:
                    def __init__(self):
                        self.position = 0

                    def get(self):
                        if self.empty():
                            raise KeyboardInterrupt
                        chunk = samples[self.position : self.position + 1600]
                        self.position += len(chunk)
                        return chunk

                    get_nowait = get

                    def empty(self):
                        return self.position == len(samples)

                scope["samples_queue"] = ReplayQueue()
                scope["start_recording"] = lambda: None
                scope["sherpa_onnx"] = types.SimpleNamespace(
                    VadModelConfig=sherpa_onnx.VadModelConfig,
                    VoiceActivityDetector=sherpa_onnx.VoiceActivityDetector,
                    Display=lambda: types.SimpleNamespace(
                        update_text=lambda text: None,
                        finalize_current_sentence=lambda: None,
                        display=lambda: None,
                    ),
                )
                ticks = iter(np.arange(0, 100000, 0.3))
                scope["time"] = types.SimpleNamespace(monotonic=lambda: next(ticks))
            if name.startswith("generate-subtitles"):
                pcm = (samples * 32768).clip(-32768, 32767).astype("<i2")
                scope["subprocess"] = types.SimpleNamespace(
                    PIPE=-1,
                    DEVNULL=-3,
                    Popen=lambda *a, **kw: types.SimpleNamespace(
                        stdout=io.BytesIO(pcm.tobytes())
                    ),
                )

                def remote_recognize(wav):
                    with wave.open(io.BytesIO(wav)) as f:
                        self.assertEqual(f.getframerate(), 16000)
                        self.assertGreater(f.getnframes(), 0)
                    delivered.append(len(wav))
                    return "test speech"

                scope["DoubaoAsrClient"] = lambda **kw: types.SimpleNamespace(
                    recognize=remote_recognize
                )
            # Keep long fixture transcripts out of CI logs.
            with contextlib.redirect_stdout(io.StringIO()):
                main()
            if name.startswith("generate-subtitles"):
                self.assertIn("test speech", source.with_suffix(".srt").read_text())
            self.assertTrue(delivered, f"{name} did not deliver any speech")
            print(f"{name}: delivered {len(delivered)} speech outputs")

    def test_microphone_pipelines(self):
        names = [
            "vad-microphone.py",
            "vad-alsa.py",
            "vad-remove-non-speech-segments-alsa.py",
            "vad-with-non-streaming-asr.py",
            "speaker-identification-with-vad.py",
            "speaker-identification-with-vad-dynamic.py",
            "speaker-identification-with-vad-non-streaming-asr.py",
            "speaker-identification-with-vad-non-streaming-asr-alsa.py",
            "simulate-streaming-paraformer-microphone.py",
            "simulate-streaming-sense-voice-microphone.py",
        ]
        for name in names:
            with self.subTest(example=name):
                self.check_pipeline(name)

    def test_subtitle_pipelines(self):
        for name in ("generate-subtitles.py", "generate-subtitles-doubao.py"):
            with self.subTest(example=name):
                self.check_pipeline(name)


if __name__ == "__main__":
    unittest.main()
