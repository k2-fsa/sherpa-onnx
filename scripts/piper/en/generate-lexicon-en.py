#!/usr/bin/env python3
# Copyright    2026  mienaiKnife
#
# Generate a lexicon for English Piper/VITS models and Kokoro v0.19 from
# the Misaki English dictionaries.
#
# Misaki (https://github.com/hexgrad/misaki) is licensed under Apache-2.0.
# Its dictionaries use Misaki's own phoneme set. We convert it to the
# espeak-ng IPA phonemes used by Piper and Kokoro with the official mapping
# from https://github.com/hexgrad/misaki/blob/main/EN_PHONES.md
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

# Pin the dictionary version so that the generated lexicon is reproducible.
MISAKI_COMMIT = "fba1236595f2d2bf21d414ba6e57d25256afada3"
MISAKI_DATA_URL = (
    "https://raw.githubusercontent.com/hexgrad/misaki/"
    f"{MISAKI_COMMIT}/misaki/data/{{lang}}_{{kind}}.json"
)

# All phonemes that can appear after converting Misaki's English phonemes
# to espeak-ng IPA. They are also present in the English Piper tokens.txt
# files and in the Kokoro v0.19 vocabulary.
PIPER_EN_PHONEMES = set("abdefhijklmnopstuvwzæðŋɑɒɔəɛɜɡɪɹɾʃʊʌʒʔˈˌːθᵻ")

# Static-lexicon overrides where Misaki's dictionary relies on runtime context
# rules. For example, Misaki's en-us dictionary stores "the" as "ði" and
# switches to "ðə" before consonants in code; in a static lexicon, "ðə" is
# the expected default (matching en-gb and the previous lexicon-en-us.txt).
OVERRIDES = {
    "us": {
        "the": "ðə",
    },
    "gb": {},
}


def to_espeak(phonemes: str) -> str:
    """Convert Misaki phonemes to espeak-ng IPA phonemes."""
    # https://github.com/hexgrad/misaki/blob/main/EN_PHONES.md#-misaki-to-espeak
    phonemes = phonemes.replace("ʤ", "dʒ").replace("ʧ", "tʃ")
    phonemes = (
        phonemes.replace("A", "eɪ")
        .replace("I", "aɪ")
        .replace("Y", "ɔɪ")
        .replace("O", "oʊ")
        .replace("Q", "əʊ")
        .replace("W", "aʊ")
    )
    return phonemes.replace("ᵊ", "ə")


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


def load_misaki_dictionary(lang: str, kind: str, data_dir: Path):
    assert kind in ("gold", "silver"), kind
    # Cache by commit so that changing MISAKI_COMMIT cannot reuse stale data.
    filename = data_dir / MISAKI_COMMIT / f"{lang}_{kind}.json"
    download(MISAKI_DATA_URL.format(lang=lang, kind=kind), filename)
    with open(filename, encoding="utf-8") as f:
        return json.load(f)


def convert_phonemes(word: str, phonemes: str) -> str:
    phonemes = to_espeak(phonemes)
    unsupported = set(phonemes) - PIPER_EN_PHONEMES
    if unsupported:
        raise ValueError(
            f"Unsupported phonemes {sorted(unsupported)} for {word!r}: " f"{phonemes!r}"
        )
    # The lexicon loader treats one space-separated phone as one token.
    return " ".join(phonemes)


def generate_lexicon(lang: str, data_dir: Path):
    assert lang in ("us", "gb"), lang

    gold = load_misaki_dictionary(lang, "gold", data_dir)
    silver = load_misaki_dictionary(lang, "silver", data_dir)

    # Apply entries in ascending priority order (later writes win):
    #   1. non-lowercase silver
    #   2. non-lowercase gold
    #   3. exact lowercase silver
    #   4. exact lowercase gold
    # This prevents uppercase acronyms in gold (e.g. "CITES") from clobbering
    # common lowercase words in silver (e.g. "cites"), and avoids depending on
    # JSON key ordering when multiple casings exist for the same word.
    tiers = (
        (silver, False),
        (gold, False),
        (silver, True),
        (gold, True),
    )

    lexicon = {}
    for dictionary, want_lowercase in tiers:
        for word in sorted(dictionary):
            stripped = word.strip()
            key = " ".join(stripped.split()).lower()
            if not key or "||" in key or key.startswith("#"):
                continue
            if (stripped == key) != want_lowercase:
                continue

            value = dictionary[word]
            if isinstance(value, str):
                phonemes = value
            elif isinstance(value, dict):
                # Some words have different pronunciations for different
                # part-of-speech tags. We keep only the default one.
                phonemes = value.get("DEFAULT")
            else:
                phonemes = None

            if not phonemes:
                continue

            lexicon[key] = convert_phonemes(word, phonemes)

    for word, phonemes in OVERRIDES[lang].items():
        lexicon[word] = convert_phonemes(word, phonemes)

    return lexicon


def load_multiword_entries(filenames) -> dict:
    """Load multiword entries from existing lexicon or phrase files.

    Single-word entries are deliberately not preserved: the Misaki
    dictionaries replace them. Multiword entries carry context-dependent
    pronunciations (for example, "I have read") that Misaki does not provide.
    """
    entries = {}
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


def save_lexicon(
    filename: Path,
    lexicon,
    lang: str,
    num_preserved: int = 0,
) -> None:
    with open(filename, "w", encoding="utf-8") as f:
        f.write("# Lexicon: word(s) || space-separated phones\n")
        f.write("# Generated by scripts/piper/en/generate-lexicon-en.py\n")
        f.write("# Source: Misaki (https://github.com/hexgrad/misaki), Apache-2.0\n")
        f.write(f"# Misaki commit: {MISAKI_COMMIT}\n")
        f.write(f"# Language: en-{lang}\n")
        f.write(f"# Entries: {len(lexicon)}\n")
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

    lexicon = generate_lexicon(lang, args.data_dir)

    num_preserved = 0
    for word, phones in load_multiword_entries(phrase_files).items():
        if word not in lexicon:
            lexicon[word] = phones
            num_preserved += 1

    save_lexicon(output, lexicon, lang, num_preserved)
    print(f"Saved {len(lexicon)} entries to {output}")
    if num_preserved:
        print(f"Preserved {num_preserved} multiword entries")


if __name__ == "__main__":
    main()
