#!/usr/bin/env python3
# Copyright    2026  Doruk Dumlu
#
# Generate a Turkish lexicon for Piper/VITS models (e.g. tr_TR-dfki-medium,
# tr_TR-fahrettin-medium, tr_TR-fettah-medium) after espeak-ng was removed
# from sherpa-onnx (#4055).
#
# Words come from the Turkish word list of wordfreq
# (https://github.com/rspeer/wordfreq). Each word is phonemized with
# piper_phonemize (espeak-ng voice "tr"), which is the frontend these models
# were trained with. We also add the Turkish letter names and number words,
# which a text normalizer emits when it spells out acronyms and numbers.
#
# sherpa-onnx lowercases lexicon keys and input text with utf8proc, which maps
# I to i, not to the Turkish dotless ı. So a capitalized "Işık" becomes
# "işık" and never matches the key "ışık". For keys that start with ı and
# follow back-vowel harmony (ırak, ısparta, ışık, ığdır) we also write the key
# with the first ı replaced by i, unless that spelling is already a word
# (ılık/ilik) or is a common English word. The second check drops foreign
# names that wordfreq lowercased the Turkish way (Ian -> ıan, Island ->
# ısland), which would otherwise be read with ı. All-caps text (IŞIK) still
# needs Turkish lowercasing before lookup, e.g. in a text normalization rule
# FST.
#
# Turkish is agglutinative, so a word list cannot list every inflected form.
# With the full wordfreq list, 13-16% of word tokens in samples of
# Turkish Wikipedia and about 6% in a set of assistant-style sentences are
# not in the lexicon, and sherpa-onnx skips them.
#
# Install dependencies:
#   pip install piper_phonemize -f https://k2-fsa.github.io/icefall/piper_phonemize.html
#   pip install wordfreq==3.1.1
#
# Usage:
#   python3 generate-lexicon-tr.py --output lexicon-tr.txt
#
# The generated file uses the new lexicon format:
#
#   word || phone1 phone2 ...
import argparse
import importlib.metadata
import re
from pathlib import Path
from typing import Dict, Iterable, List

try:
    from piper_phonemize import phonemize_espeak
except Exception as ex:
    raise RuntimeError(
        f"{ex}\nPlease run:\n"
        "  pip install piper_phonemize -f https://k2-fsa.github.io/icefall/piper_phonemize.html"
    ) from ex

try:
    from wordfreq import top_n_list, zipf_frequency
except Exception as ex:
    raise RuntimeError(f"{ex}\nPlease run:\n  pip install wordfreq==3.1.1") from ex

ESPEAK_VOICE = "tr"

# Turkish letters, the circumflex vowels still used in some words (kâr, hâlâ,
# millî), and q, w, x for loanwords and names (espeak reads them with Turkish
# spelling rules, as in 1.x).
WORD_RE = re.compile(r"^[a-zçğıöşüâîû]+$")
VOWEL_LETTERS = set("aeıioöuüâîû")
BACK_VOWEL_LETTERS = set("aıouâû")

# With wordfreq 3.1.1 the foreign names start at 2.54 (isuzu); the most
# frequent Turkish key in English is irak at 2.05.
MAX_ENGLISH_ZIPF = 2.5

# Turkish letter names (k is "ke" in the alphabet, "ka" in speech).
LETTER_NAMES = """
a be ce çe de e fe ge yumuşak he ı i je ke ka le me ne o ö pe re se şe te u ü
ve ye ze
""".split()

NUMBER_WORDS = """
sıfır bir iki üç dört beş altı yedi sekiz dokuz
on yirmi otuz kırk elli altmış yetmiş seksen doksan
yüz bin milyon milyar trilyon katrilyon
virgül eksi artı buçuk yarım çeyrek
""".split()


def tr_lower(s: str) -> str:
    return s.replace("I", "ı").replace("İ", "i").lower()


def load_words(max_words: int) -> List[str]:
    words = set()
    for w in top_n_list("tr", max_words):
        w = tr_lower(w)
        if WORD_RE.match(w):
            words.add(w)
    words.update(LETTER_NAMES)
    words.update(NUMBER_WORDS)
    return sorted(words)


def phonemize_word(word: str) -> List[List[str]]:
    """Phones of each word espeak finds in `word`."""
    words: List[List[str]] = [[]]
    for sentence in phonemize_espeak(word, ESPEAK_VOICE):
        for p in sentence:
            if p.isspace():
                if words[-1]:
                    words.append([])
            else:
                words[-1].append(p)
    return [w for w in words if w]


def generate_lexicon(words: Iterable[str]) -> Dict[str, str]:
    lexicon: Dict[str, str] = {}
    skipped = 0
    for word in words:
        pieces = phonemize_word(word)
        if len(pieces) != 1:
            # Empty, or read as several words (only "ğ" -> "yumuşak ge").
            skipped += 1
            continue
        lexicon[word] = " ".join(pieces[0])
    if skipped:
        print(f"Skipped {skipped} words that espeak does not read as one word")
    return lexicon


def add_dotted_i_keys(lexicon: Dict[str, str]) -> int:
    """Add the key sherpa-onnx looks up for a capitalized ı-word (see top)."""
    added = 0
    for word in sorted(lexicon):
        vowels = [c for c in word if c in VOWEL_LETTERS]
        if not word.startswith("ı") or len(vowels) < 2:
            continue  # ıbm, ımf: wordfreq's Turkish lowercasing of IBM, IMF
        if not BACK_VOWEL_LETTERS.issuperset(vowels):
            continue  # ıllinois, ıeee
        alias = "i" + word[1:]
        if alias in lexicon or zipf_frequency(alias, "en") >= MAX_ENGLISH_ZIPF:
            continue
        lexicon[alias] = lexicon[word]
        added += 1
    return added


def save_lexicon(filename: Path, lexicon: Dict[str, str]) -> None:
    with open(filename, "w", encoding="utf-8") as f:
        f.write("# Turkish lexicon for Piper/VITS models\n")
        f.write(
            f"# Generated by generate-lexicon-tr.py with espeak-ng voice '{ESPEAK_VOICE}'\n"
        )
        f.write(
            f"# Word list: wordfreq {importlib.metadata.version('wordfreq')} "
            "(https://github.com/rspeer/wordfreq), data CC BY-SA 4.0\n"
        )
        for word in sorted(lexicon):
            f.write(f"{word} || {lexicon[word]}\n")


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("lexicon-tr.txt"),
        help="Output filename",
    )
    parser.add_argument(
        "--max-words",
        type=int,
        default=1000000,
        help="Take at most this many words from the wordfreq list",
    )
    return parser.parse_args()


def main():
    args = get_args()
    words = load_words(args.max_words)
    print(f"Loaded {len(words)} words")
    lexicon = generate_lexicon(words)
    print(f"Added {add_dotted_i_keys(lexicon)} keys with i for ı")
    save_lexicon(args.output, lexicon)
    print(f"Saved {len(lexicon)} entries to {args.output}")


if __name__ == "__main__":
    main()
