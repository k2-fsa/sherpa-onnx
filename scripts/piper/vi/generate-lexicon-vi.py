#!/usr/bin/env python3
# Copyright    2026  Tran Hoai Phu
#
# Generate a Vietnamese lexicon for Piper/VITS models (e.g. vi_VN-25hours_single,
# vi_VN-vais1000) after espeak-ng was removed from sherpa-onnx (#4055).
#
# Vietnamese is written one syllable per word, and the set of valid syllables
# is closed. We enumerate every onset + rhyme + tone that Vietnamese spelling
# allows and phonemize each syllable with piper_phonemize (espeak-ng voice
# "vi"), which is the frontend these models were trained with. Running text
# then only needs lookups, not a G2P model.
#
# Both tone-mark placements are emitted for open oa/oe/uy syllables, e.g.
# "hòa" and "hoà", "thủy" and "thuỷ", since both are common in real text.
#
# Install dependency:
#   pip install piper_phonemize -f https://k2-fsa.github.io/icefall/piper_phonemize.html
#
# Usage:
#   python3 generate-lexicon-vi.py --output lexicon-vi.txt
#
# The generated file uses the new lexicon format:
#
#   word || phone1 phone2 ...
import argparse
import unicodedata
from pathlib import Path
from typing import Dict, Iterable, List

try:
    from piper_phonemize import phonemize_espeak
except Exception as ex:
    raise RuntimeError(
        f"{ex}\nPlease run:\n"
        "  pip install piper_phonemize -f https://k2-fsa.github.io/icefall/piper_phonemize.html"
    ) from ex

ESPEAK_VOICE = "vi"

ONSETS = [
    "", "b", "c", "ch", "d", "đ", "g", "gh", "gi", "h", "k", "kh", "l", "m",
    "n", "ng", "ngh", "nh", "p", "ph", "qu", "r", "s", "t", "th", "tr", "v",
    "x",
]  # fmt: skip

# Rhymes without tone marks. ă and â never appear without a final consonant.
RHYMES = """
a ai ao au ay ac ach am an ang anh ap at
ăc ăm ăn ăng ăp ăt
âu ây âc âm ân âng âp ât
e eo ec em en eng ep et
ê êu êch êm ên ênh êp êt
i ia iu ich im in inh ip it
iêu iêc iêm iên iêng iêp iêt
yêu yêm yên yêt
y
o oa oai oay oac oach oam oan oang oanh oap oat
oăc oăm oăn oăng oăt
oe oeo oec oen oet
oi oc om on ong op ot oong ooc
ô ôi ôc ôm ôn ông ôp ôt
ơ ơi ơm ơn ơp ơt
u ua ui uc um un ung up ut
uân uâng uât uây
uê uêch uênh
uơ
uy uya uyu uych uyn uynh uyp uyt
uyên uyêt
uôi uôc uôm uôn uông uôt
ư ưa ưi ưu ưc ưm ưn ưng ưt
ươi ươu ươc ươm ươn ương ươp ươt
""".split()

# Combining tone marks: ngang, huyền, sắc, hỏi, ngã, nặng.
TONES = ["", "\u0300", "\u0301", "\u0309", "\u0303", "\u0323"]
CHECKED_TONES = ["\u0301", "\u0323"]  # syllables ending in p/t/c/ch

VOWELS = set("aăâeêioôơuưy")
MARKED = set("ăâêôơư")
FRONT = ("e", "ê", "i", "y")


def is_checked(rhyme: str) -> bool:
    return rhyme.endswith(("p", "t", "c", "ch"))


def tone_positions(rhyme: str) -> List[int]:
    """Indices in `rhyme` that may carry the tone mark.

    Usually one; two for open oa/oe/uy, which have an old and a new style.
    """
    nucleus = [i for i, ch in enumerate(rhyme) if ch in VOWELS]
    has_coda = nucleus[-1] != len(rhyme) - 1

    marked = [i for i in nucleus if rhyme[i] in MARKED]
    if marked:
        return [marked[-1]]  # ươ -> ơ
    if has_coda:
        return [nucleus[-1]]
    if len(nucleus) == 1:
        return nucleus
    if len(nucleus) == 3:
        return [nucleus[1]]  # oai, oay, oeo, uya, uyu
    if rhyme in ("oa", "oe", "uy"):
        return [nucleus[0], nucleus[1]]  # hòa / hoà, thủy / thuỷ
    return [nucleus[0]]  # ai, ao, ia, ua, ui, ...


def spelling_ok(onset: str, rhyme: str) -> bool:
    first = rhyme[0]
    if onset in ("c", "g", "ng") and first in FRONT:
        return False
    if onset in ("k", "gh", "ngh") and first not in FRONT:
        return False
    if onset == "qu" and first in ("o", "u", "ư"):
        return False
    if onset == "gi" and first in ("i", "y"):
        return False  # written with onset "g": gì, gìn, giếng -> see below
    if rhyme.startswith("yê") and onset not in ("", "qu"):
        return False  # yêu, yên; after qu: quyền, quyết
    if rhyme.startswith(("iê", "ia")) and onset == "":
        return False
    return True


def apply_tone(rhyme: str, pos: int, tone: str) -> str:
    i = pos + 1  # combining mark goes right after the vowel
    return unicodedata.normalize("NFC", rhyme[:i] + tone + rhyme[i:])


def toned_rhymes(rhyme: str) -> Iterable[str]:
    tones = CHECKED_TONES if is_checked(rhyme) else TONES
    for tone in tones:
        for pos in tone_positions(rhyme):
            yield apply_tone(rhyme, pos, tone)


def generate_syllables() -> List[str]:
    syllables = set()
    for onset in ONSETS:
        for rhyme in RHYMES:
            if not spelling_ok(onset, rhyme):
                continue
            for r in toned_rhymes(rhyme):
                syllables.add(onset + r)

    # "gi" followed by a rhyme starting with i/iê is written with a single i:
    # gì, gìn, giếng.
    for rhyme in RHYMES:
        if rhyme.startswith("iê"):
            for r in toned_rhymes(rhyme):
                syllables.add("g" + r)  # giếng, giêng
        elif rhyme.startswith("i") and not rhyme.startswith("ia"):
            for r in toned_rhymes(rhyme):
                syllables.add("g" + r)  # gì, gìn, gịt

    # "qu" already includes the u-glide, so uy + coda drops the leading u:
    # quýt, quỵt, quỳnh, quýnh, quỵch. (qu + y/yên/yêt are already covered above.)
    for rhyme in ("ych", "yn", "ynh", "yp", "yt"):
        for r in toned_rhymes(rhyme):
            syllables.add("qu" + r)
    return sorted(syllables)


def phonemize_word(word: str) -> str:
    sentences = phonemize_espeak(word, ESPEAK_VOICE)
    phones = [p for sentence in sentences for p in sentence if not p.isspace()]
    return " ".join(phones)


def generate_lexicon(words: Iterable[str]) -> Dict[str, str]:
    lexicon: Dict[str, str] = {}
    skipped = 0
    for word in words:
        phones = phonemize_word(word)
        if not phones:
            skipped += 1
            continue
        lexicon[word] = phones
    if skipped:
        print(f"Skipped {skipped} syllables with empty phonemization")
    return lexicon


def save_lexicon(filename: Path, lexicon: Dict[str, str]) -> None:
    with open(filename, "w", encoding="utf-8") as f:
        f.write("# Vietnamese lexicon for Piper/VITS models\n")
        f.write(
            f"# Generated by generate-lexicon-vi.py with espeak-ng voice '{ESPEAK_VOICE}'\n"
        )
        for word in sorted(lexicon):
            f.write(f"{word} || {lexicon[word]}\n")


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("lexicon-vi.txt"),
        help="Output filename",
    )
    return parser.parse_args()


def main():
    args = get_args()
    syllables = generate_syllables()
    print(f"Generated {len(syllables)} syllables")
    lexicon = generate_lexicon(syllables)
    save_lexicon(args.output, lexicon)
    print(f"Saved {len(lexicon)} entries to {args.output}")


if __name__ == "__main__":
    main()
