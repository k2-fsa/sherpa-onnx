#!/usr/bin/env python3
# Copyright (c)  2026  Xiaomi Corporation
#
# Pure Python onnxruntime runner for Libra-TTS (three ONNX graphs: talker,
# predictor and codec decoder). Decoding loop adapted from upstream Libra-TTS
# (https://github.com/ekambrar100/Libra-TTS, Apache-2.0 license).

import json
import os
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import onnxruntime as ort

from text_frontend import (
    FrontEnd,
    Tokenizer,
    build_prompt,
    first_code,
    language_runs,
    residual_code,
    sample,
)

CHUNK = 8  # decoder frames per call; the carried state makes chunking equal to one pass


@dataclass
class GeneratedAudio:
    samples: np.ndarray
    sample_rate: int


def end_run_on(
    audio,
    estimated_frames,
    sample_rate=24000,
    frame_rate=12.5,
    silence_db=-50.0,
    silent_s=3.5,
    min_fraction=0.3,
    tail_s=0.35,
):
    """Trim trailing near-silence padding once speech has finished, keeping tail_s."""
    n = int(round(sample_rate / frame_rate))
    k = len(audio) // n
    loud = np.square(audio[: k * n].reshape(k, n).astype(np.float64)).mean(1) > 10 ** (
        silence_db / 10
    )
    need = max(1, int(round(silent_s * frame_rate)))
    voiced, run, last = False, 0, 0
    for i, v in enumerate(loud):
        if v:
            voiced, run, last = True, 0, i + 1
        elif voiced:
            run += 1
            if run >= need and i + 1 >= min_fraction * estimated_frames:
                return audio[: last * n + int(round(tail_s * sample_rate))]
    return audio


def style_text(
    cfg: dict, style: Optional[str], pace: Optional[str] = None
) -> Optional[str]:
    styles = cfg.get("styles", {})
    paces = cfg.get("paces", {})
    if style is None:
        if pace is not None:
            raise ValueError("pace needs a style, e.g. style='calm', pace='slow'")
        return None
    s = style.strip().lower()
    if s in styles:
        s = styles[s][0]
    elif not any(s in ph for ph in styles.values()):
        raise ValueError(f"unknown style {style!r}; one of {', '.join(styles)}")
    if pace is not None:
        if pace not in paces:
            raise ValueError(f"unknown pace {pace!r}; one of {', '.join(paces)}")
        s += ", " + paces[pace]
    return s


class LibraTts:
    """Offline text-to-speech for Libra-TTS using only the onnxruntime Python API."""

    def __init__(
        self,
        model_dir: str,
        num_threads: int = 2,
        provider: str = "cpu",
        providers: Optional[List[str]] = None,
    ):
        if providers is None:
            if provider == "cpu":
                providers = ["CPUExecutionProvider"]
            elif provider == "cuda":
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            else:
                raise ValueError(
                    f"unknown provider {provider!r}; pass 'cpu', 'cuda' or providers=..."
                )

        so = ort.SessionOptions()
        if num_threads:
            so.intra_op_num_threads = num_threads
        so.inter_op_num_threads = 1
        # The three sessions alternate every few milliseconds; spinning pools fight over the cores.
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")

        def load(name):
            path = os.path.join(model_dir, name)
            if not os.path.isfile(path):
                raise FileNotFoundError(path)
            return ort.InferenceSession(path, so, providers=providers)

        self.cfg = json.load(
            open(os.path.join(model_dir, "config.json"), encoding="utf-8")
        )
        self.talker = load("talker.onnx")
        self.predictor = load("predictor.onnx")
        self.decoder = load("decoder.onnx")

        self.metadata = dict(self.talker.get_modelmeta().custom_metadata_map)
        if self.metadata.get("model_type") not in (None, "libra-tts"):
            raise ValueError(
                f"unexpected model_type in metadata: {self.metadata.get('model_type')}"
            )

        self.num_threads = num_threads
        self.providers = self.talker.get_providers()
        self.sample_rate = int(self.cfg["sample_rate"])
        self.voices = [v["name"] for v in self.cfg["voices"]]
        self.languages = sorted(self.cfg["languages"])

        self.tok = Tokenizer(os.path.join(model_dir, "tokenizer.json"))
        self.front = FrontEnd(model_dir, self.cfg, self.tok)
        self.default_voice = self.cfg.get("default_voice", "nina")
        self.num_groups = self.cfg["num_code_groups"]

        t, p = self.cfg["talker"], self.cfg["predictor"]
        self.kv_talker = (t["layers"], 1, t["kv_heads"], 0, t["head_dim"])
        self.kv_pred = (p["layers"], 1, p["kv_heads"], 0, p["head_dim"])
        self.eos = self.cfg["codec_ids"]["eos"]
        self.suppressed = tuple(self.cfg["suppressed_code0"])
        self.dec_state = [
            (i.name, i.shape)
            for i in self.decoder.get_inputs()
            if i.name not in ("codes", "start")
        ]

    def _talker(self, prompt, codes, k, v):
        n = len(prompt) if prompt is not None else 0
        feed = {
            "text_ids": (prompt.text_ids if n else np.zeros(0, np.int64)).astype(
                np.int64
            )[None],
            "text_mask": (prompt.text_mask if n else np.zeros(0)).astype(np.float32)[
                None
            ],
            "codec_ids": (prompt.codec_ids if n else np.zeros(0, np.int64)).astype(
                np.int64
            )[None],
            "codec_mask": (prompt.codec_mask if n else np.zeros(0)).astype(np.float32)[
                None
            ],
            "codes": (
                codes if codes is not None else np.zeros((0, self.num_groups))
            ).astype(np.int64)[None],
            "past_k": k,
            "past_v": v,
        }
        return self.talker.run(
            None, feed
        )  # h [1, D], logits [1, V], present_k, present_v

    def _residuals(
        self, h: np.ndarray, c0: int, seed: int, frame: int, s: dict
    ) -> list:
        k = v = np.zeros(self.kv_pred, np.float32)
        _, k, v = self.predictor.run(
            None,
            {
                "h": h,
                "code": np.array([c0], np.int64),
                "past_k": k,
                "past_v": v,
            },
        )
        codes, code = [c0], c0
        for g in range(1, self.num_groups):
            lg, k, v = self.predictor.run(
                None,
                {
                    "h": h,
                    "code": np.array([code], np.int64),
                    "past_k": k,
                    "past_v": v,
                },
            )
            code = sample(residual_code(lg[0], s), seed, frame, g)
            codes.append(code)
        return codes

    def generate_utterance(
        self, prompt, seed: int, max_frames: int, sampling: Optional[dict] = None
    ) -> np.ndarray:
        """Generate one utterance's codec codes as int16 [T, num_groups] (EOS excluded)."""
        s = sampling or self.cfg["sampling"]
        z = np.zeros(self.kv_talker, np.float32)
        h, lg, k, v = self._talker(prompt, None, z, z)
        seen = np.zeros(lg.shape[-1], bool)
        frames = []
        for f in range(max_frames):
            c0 = sample(
                first_code(lg[0], seen, f, s, self.eos, self.suppressed), seed, f, 0
            )
            if c0 == self.eos:
                break
            seen[c0] = True
            codes = self._residuals(h, c0, seed, f, s)
            frames.append(codes)
            if f + 1 < max_frames:
                h, lg, k, v = self._talker(None, np.array([codes]), k, v)
        return np.array(frames, np.int16).reshape(-1, self.num_groups)

    def decode_codes(self, codes: np.ndarray) -> np.ndarray:
        """Decode codec codes [T, 16] into float32 samples at 24 kHz, streamed CHUNK frames at a time."""
        c = np.clip(np.asarray(codes, np.int64), 0, None)
        state = {n: np.zeros(shape, np.float32) for n, shape in self.dec_state}
        names, out = ["wave"] + ["new_" + n for n, _ in self.dec_state], []
        for s in range(0, c.shape[0], CHUNK):
            end = s + CHUNK
            r = self.decoder.run(
                names,
                {
                    "codes": c[None, s:end],
                    "start": np.array([s], np.int64),
                    **state,
                },
            )
            out.append(r[0][0])
            state = dict(zip((n for n, _ in self.dec_state), r[1:]))
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    def generate(
        self,
        text: str,
        voice: Optional[str] = None,
        lang: str = "auto",
        style: Optional[str] = None,
        pace: Optional[str] = None,
        seed: int = 0,
        gap: float = 0.3,
    ) -> GeneratedAudio:
        """Synthesize text into 24 kHz float32 audio. Latin-script text defaults to English under
        lang='auto'; pass lang='es'/'de'/'fr' etc. for other Latin-script languages."""
        voice = (voice or self.default_voice).lower()
        if voice not in self.voices:
            raise ValueError(
                f"unknown voice {voice!r}; one of {', '.join(self.voices)}"
            )
        runs = language_runs(text) if lang == "auto" else [(lang, text)]
        for lg, _ in runs:
            if lg not in self.cfg["languages"]:
                raise ValueError(
                    f"unknown language {lg!r}; one of {', '.join(self.languages)}"
                )

        instruction = style_text(self.cfg, style, pace)
        style_ids = self.tok.encode_style(instruction) if instruction else None
        utts = [(lg, u) for lg, t in runs for u in self.front.utterances(t, lg)]
        if not utts:
            return GeneratedAudio(np.zeros(0, np.float32), self.sample_rate)

        prompts = [
            build_prompt(self.cfg, self.front.encode(u, lg), voice, lg, style_ids)
            for lg, u in utts
        ]
        est = [
            len(u)
            / self.cfg["languages"][lg]["chars_per_second"]
            * self.cfg["frame_rate"]
            for lg, u in utts
        ]
        caps = [min(self.cfg["max_frames"], int(e * 2.5) + 75) for e in est]
        seeds = [(seed * 1000003 + 7919 * i) & 0x7FFFFFFF for i in range(len(utts))]

        pause = np.zeros(int(gap * self.sample_rate), np.float32)
        parts: List[np.ndarray] = []
        for p, sd, cap, e in zip(prompts, seeds, caps, est):
            codes = self.generate_utterance(p, sd, cap)
            audio = self.decode_codes(codes)
            audio = end_run_on(audio, e, self.sample_rate, self.cfg["frame_rate"])
            parts += [audio, pause]
        return GeneratedAudio(np.concatenate(parts[:-1]), self.sample_rate)
