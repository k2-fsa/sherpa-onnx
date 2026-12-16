#!/usr/bin/env python3

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnxruntime as ort

from export import export


def sha256_file(path: Path) -> bytes:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.digest()


def run(session, ids, style):
    return session.run(
        ["waveform", "durations"],
        {
            "input_ids": np.asarray([ids], dtype=np.int64),
            "style": style.reshape(1, -1),
            "speed": np.asarray([1.0], dtype=np.float32),
        },
    )


class TestExport(unittest.TestCase):
    def test_int8(self):
        self.check_export("int8")

    def test_int4(self):
        self.check_export("int4")

    def check_export(self, weights):
        config = json.loads((SOURCE / "config.json").read_text(encoding="utf-8"))
        original = SOURCE / config["languages"]["en"]["model_files"][weights]
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "export"
            export(SOURCE, output, weights)
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(manifest["sample_rate"], 24000)
            self.assertEqual(manifest["default_language"], "en")
            self.assertEqual(manifest["weights"], weights)
            self.assertEqual(set(manifest["languages"]), set(config["languages"]))
            self.assertEqual(
                (manifest["start_id"], manifest["end_id"], manifest["pad_id"]),
                (0, 10, 0),
            )

            tokens = {
                token: int(idx)
                for token, idx in (
                    line.rsplit(" ", 1)
                    for line in (output / "tokens.txt")
                    .read_text(encoding="utf-8")
                    .splitlines()
                )
            }
            upstream_vocab = json.loads(
                (SOURCE / config["vocab"]).read_text(encoding="utf-8")
            )
            self.assertEqual(tokens, upstream_vocab)
            self.assertEqual(sha256_file(original), sha256_file(output / "model.onnx"))

            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            providers = ["CPUExecutionProvider"]
            session = ort.InferenceSession(output / "model.onnx", options, providers)
            reference = ort.InferenceSession(original, options, providers)
            for code, language in manifest["languages"].items():
                with self.subTest(language=code):
                    speakers = [v["key"] for v in config["voices"][code]]
                    self.assertEqual(language["speakers"], speakers)
                    styles = np.fromfile(
                        output / language["file"], dtype="<f4"
                    ).reshape(len(speakers), *manifest["style_shape"])
                    with np.load(SOURCE / config["languages"][code]["voices"]) as pack:
                        np.testing.assert_array_equal(
                            styles, np.stack([pack[speaker] for speaker in speakers])
                        )
                        if code in ("en", "es"):
                            phonemes = "həloʊ." if code == "en" else "ola."
                            ids = [0, *(tokens[ch] for ch in phonemes), 10, 0]
                            row = len(ids) - 1
                            actual = run(session, ids, styles[0, row])
                            expected = run(reference, ids, pack[speakers[0]][row])
                            waveform, durations = actual
                            self.assertTrue(np.isfinite(waveform).all())
                            self.assertGreater(np.max(np.abs(waveform)), 0.0)
                            self.assertEqual(durations.shape, (len(ids),))
                            np.testing.assert_array_equal(waveform, expected[0])
                            np.testing.assert_array_equal(durations, expected[1])


if __name__ == "__main__":
    SOURCE = Path(sys.argv.pop(1))
    unittest.main()
