#!/usr/bin/env python3
# Copyright    2026  mienaiKnife
#
# Generate lexicons for English Piper/VITS, Kitten, Matcha, and Kokoro v0.19
# models using Misaki's English word lists and piper_phonemize.
#
# Words are gathered from all four Misaki English dictionaries (US/GB gold and
# silver; https://github.com/hexgrad/misaki, Apache-2.0) plus any extra
# single-word lists provided via --extra-words-from, and each word is
# phonemized with piper_phonemize (espeak-ng) so that pronunciations match the
# models' training frontend.
#
# Install dependency:
#   pip install piper_phonemize -f https://k2-fsa.github.io/icefall/piper_phonemize.html
#
# Usage:
#   ./run.sh
#
# To generate a single lexicon directly:
#   python3 generate-lexicon-en.py --lang gb
#
# The generated file uses the new lexicon format:
#
#   word(s) || phone1 phone2 ...

import argparse
import json
import shutil
import tempfile
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, Set

try:
    from piper_phonemize import phonemize_espeak
except Exception as ex:
    raise RuntimeError(
        f"{ex}\nPlease run:\n"
        "  pip install piper_phonemize -f https://k2-fsa.github.io/icefall/piper_phonemize.html"
    ) from ex

# Pin the dictionary version so that the word list is reproducible.
MISAKI_COMMIT = "fba1236595f2d2bf21d414ba6e57d25256afada3"
MISAKI_DATA_URL = (
    "https://raw.githubusercontent.com/hexgrad/misaki/"
    f"{MISAKI_COMMIT}/misaki/data/{{lang}}_{{kind}}.json"
)
MISAKI_LANGS = ("us", "gb")
MISAKI_KINDS = ("gold", "silver")

ESPEAK_VOICES = {
    "us": "en-us",
    "gb": "en-gb-x-rp",
}


def download(url: str, filename: Path, timeout: int = 60) -> None:
    if filename.is_file():
        return

    filename.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "sherpa-onnx"})
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=filename.parent,
            prefix=f".{filename.name}.",
            suffix=".tmp",
            delete=False,
        ) as dst:
            tmp_path = Path(dst.name)
            with urllib.request.urlopen(request, timeout=timeout) as src:
                shutil.copyfileobj(src, dst)
        tmp_path.replace(filename)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()


def load_misaki_dictionary(lang: str, kind: str, data_dir: Path) -> dict:
    assert kind in MISAKI_KINDS, kind
    # Cache by commit so that changing MISAKI_COMMIT cannot reuse stale data.
    filename = data_dir / MISAKI_COMMIT / f"{lang}_{kind}.json"
    download(MISAKI_DATA_URL.format(lang=lang, kind=kind), filename)
    with open(filename, encoding="utf-8") as f:
        return json.load(f)


def load_misaki_words(data_dir: Path) -> Set[str]:
    words: Set[str] = set()
    for lang in MISAKI_LANGS:
        for kind in MISAKI_KINDS:
            dictionary = load_misaki_dictionary(lang, kind, data_dir)
            for word in dictionary:
                key = " ".join(word.strip().split()).lower()
                if not key or " " in key or "||" in key or key.startswith("#"):
                    continue
                words.add(key)
    return words


def load_extra_words(filenames: Iterable[Path]) -> Set[str]:
    """Load single-word keys from existing lexicon or word-list files."""
    words: Set[str] = set()
    for filename in filenames:
        with open(filename, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "||" in line:
                    word = line.split("||", 1)[0]
                else:
                    word = line.split()[0]
                key = " ".join(word.split()).lower()
                if not key or " " in key or "||" in key or key.startswith("#"):
                    continue
                words.add(key)
    return words


def load_multiword_entries(filenames: Iterable[Path]) -> Dict[str, str]:
    """Load multiword entries from existing lexicon or phrase files.

    Single-word entries are not copied directly from old lexicons: they are
    re-phonemized with piper_phonemize. Multiword entries carry context-dependent
    pronunciations (for example, "I have read") that single-word lookup misses.
    """
    entries: Dict[str, str] = {}
    for filename in filenames:
        count = 0
        with open(filename, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "||" not in line:
                    continue

                word, phones = line.split("||", 1)
                key = " ".join(word.split()).lower()
                phones = " ".join(phones.split())
                if " " not in key or not phones or key.startswith("#"):
                    continue
                entries.setdefault(key, phones)
                count += 1
        if count == 0:
            raise ValueError(f"No multiword entries found in {filename}")
    return entries


def phonemize_word(word: str, voice: str) -> str:
    sentences = phonemize_espeak(word, voice)
    phones = [p for sentence in sentences for p in sentence if not p.isspace()]
    if word.endswith(".") and phones and phones[-1] == ".":
        phones.pop()
    return " ".join(phones)


def generate_lexicon(words: Iterable[str], lang: str) -> Dict[str, str]:
    voice = ESPEAK_VOICES[lang]
    lexicon: Dict[str, str] = {}
    skipped = 0
    for word in sorted(words):
        phones = phonemize_word(word, voice)
        if not phones:
            skipped += 1
            continue
        lexicon[word] = phones
    if skipped:
        print(f"Skipped {skipped} words with empty phonemization")
    return lexicon


def save_lexicon(
    filename: Path,
    lexicon: Dict[str, str],
    lang: str,
    num_extra: int = 0,
    num_preserved: int = 0,
) -> None:
    voice = ESPEAK_VOICES[lang]
    with open(filename, "w", encoding="utf-8") as f:
        f.write("# Lexicon: word(s) || space-separated phones\n")
        f.write("# Generated by scripts/piper/en/generate-lexicon-en.py\n")
        f.write("# Pronunciations: piper_phonemize (espeak-ng)\n")
        f.write(f"# Voice: {voice}\n")
        f.write("# Word list: Misaki (https://github.com/hexgrad/misaki), Apache-2.0\n")
        f.write(f"# Misaki commit: {MISAKI_COMMIT}\n")
        f.write(f"# Language: en-{lang}\n")
        f.write(f"# Entries: {len(lexicon)}\n")
        if num_extra:
            f.write(f"# Extra words added: {num_extra}\n")
        if num_preserved:
            f.write(f"# Preserved multiword entries: {num_preserved}\n")
        f.write("#\n")

        for word in sorted(lexicon):
            f.write(f"{word} || {lexicon[word]}\n")


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--lang",
        choices=["us", "gb"],
        default="us",
        help="English variant to generate",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory to cache the Misaki dictionaries",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output filename. Default: lexicon-en-<lang>.txt",
    )
    parser.add_argument(
        "--extra-words-from",
        type=Path,
        action="append",
        default=[],
        help=(
            "Lexicon or word-list file whose single-word entries are added to "
            "the Misaki word list before phonemizing. May be specified more than once."
        ),
    )
    parser.add_argument(
        "--preserve-phrases-from",
        type=Path,
        action="append",
        default=None,
        help=(
            "Phrase or lexicon file whose multiword entries should be kept. "
            "May be specified more than once. Defaults to "
            "phrases-en-<lang>.txt next to this script if it exists."
        ),
    )
    return parser.parse_args()


def main():
    args = get_args()

    lang = args.lang
    output = args.output
    if output is None:
        output = Path(f"lexicon-en-{lang}.txt")

    phrase_files = args.preserve_phrases_from
    if phrase_files is None:
        default_phrases = Path(__file__).resolve().parent / f"phrases-en-{lang}.txt"
        phrase_files = [default_phrases] if default_phrases.is_file() else []

    words = load_misaki_words(args.data_dir)
    print(f"Loaded {len(words)} unique words from Misaki")

    extra_words = load_extra_words(args.extra_words_from) - words
    if extra_words:
        words |= extra_words
        print(f"Added {len(extra_words)} extra words from {args.extra_words_from}")

    lexicon = generate_lexicon(words, lang)

    num_preserved = 0
    for word, phones in load_multiword_entries(phrase_files).items():
        if word not in lexicon:
            lexicon[word] = phones
            num_preserved += 1

    save_lexicon(output, lexicon, lang, len(extra_words), num_preserved)
    print(f"Saved {len(lexicon)} entries to {output}")
    if num_preserved:
        print(f"Preserved {num_preserved} multiword entries")


if __name__ == "__main__":
    main()
