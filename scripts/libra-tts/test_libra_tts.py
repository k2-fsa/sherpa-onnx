#!/usr/bin/env python3
# Copyright (c)  2026  Xiaomi Corporation

import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from libra_tts_onnx import LibraTts  # noqa: E402
from text_frontend import (  # noqa: E402
    arabic,
    arabic_number,
    detect_language,
    hash_uniform,
    language_runs,
    sentences,
    split_utterances,
)

MODEL_DIR = os.environ.get("LIBRA_TTS_MODEL_DIR", "")
NEED_MODEL = pytest.mark.skipif(
    not MODEL_DIR or not (Path(MODEL_DIR) / "talker.onnx").is_file(),
    reason="Set LIBRA_TTS_MODEL_DIR to an exported Libra-TTS folder to run model tests",
)


def test_language_detection_and_runs():
    assert detect_language("Hello world.") == "en"
    assert detect_language("今天天气很好") == "zh"
    assert detect_language("こんにちは") == "ja"
    assert detect_language("안녕하세요") == "ko"
    runs = language_runs("Hello world. 今天天气很好。 Hola.")
    assert [lg for lg, _ in runs][:2] == ["en", "zh"]


def test_sentence_splitting_keeps_abbreviations():
    s = sentences("Dr. Smith works at home. He likes tea.")
    assert len(s) == 2
    assert s[0].startswith("Dr. Smith")
    assert len(sentences("Dr. Smith works in the U.S. He likes tea.")) == 1


def test_split_utterances_respects_budget():
    parts = split_utterances(
        "one two three four five six seven eight nine ten. " * 4, 13.8, max_seconds=1.0
    )
    assert len(parts) > 1
    assert "".join(parts).count("one") == 4


def test_arabic_normalization():
    assert arabic_number(0) == "صفر"
    assert arabic_number(25) == "خمسة وعشرين"
    vowelled = "بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ ١٢٣"
    out = arabic(vowelled)
    assert "١" not in out


def test_counter_based_gumbel_is_deterministic():
    a = hash_uniform(7, 3, 2, 100)
    b = hash_uniform(7, 3, 2, 100)
    np.testing.assert_array_equal(a, b)
    assert np.all((a > 0) & (a < 1))


@pytest.fixture(scope="module")
def tts():
    t = LibraTts(
        MODEL_DIR, num_threads=2, provider=os.environ.get("LIBRA_PROVIDER", "cpu")
    )
    yield t


@NEED_MODEL
def test_metadata(tts):
    assert tts.metadata.get("model_type") == "libra-tts"
    assert int(tts.metadata["sample_rate"]) == 24000
    assert tts.sample_rate == 24000
    assert len(tts.voices) == 8


@NEED_MODEL
@pytest.mark.parametrize("voice", ["nina", "omar"])
def test_generate_english(tts, voice):
    audio = tts.generate(
        "Some days, the smallest moments are the ones we remember.",
        voice=voice,
        lang="en",
        seed=0,
    )
    s = audio.samples
    assert s.ndim == 1 and s.dtype == np.float32
    assert len(s) > 24000 and len(s) < 24000 * 30
    assert np.all(np.isfinite(s))
    assert np.max(np.abs(s)) <= 1.0
    assert float(np.sqrt(np.mean(s**2))) > 1e-3


@NEED_MODEL
def test_generate_chinese_and_spanish(tts):
    zh = tts.generate(
        "今天天气很好，我们去公园散步吧。", voice="aliya", lang="zh", seed=0
    )
    es = tts.generate(
        "Hola, ¿qué tal? Hoy es un buen día.", voice="jon", lang="es", seed=0
    )
    for a in (zh, es):
        assert len(a.samples) > 12000
        assert np.all(np.isfinite(a.samples))


@NEED_MODEL
def test_generate_auto_lang_and_multisentence(tts):
    audio = tts.generate("Hello world. 今天天气很好。", voice="nina", seed=0)
    assert len(audio.samples) > 12000
    assert np.all(np.isfinite(audio.samples))


@NEED_MODEL
def test_same_seed_reproducible(tts):
    text = "Hello from Libra TTS."
    a = tts.generate(text, voice="nina", lang="en", seed=42)
    b = tts.generate(text, voice="nina", lang="en", seed=42)
    assert len(a.samples) == len(b.samples)
    np.testing.assert_allclose(a.samples, b.samples, rtol=0, atol=1e-5)
