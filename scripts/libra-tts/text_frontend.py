#!/usr/bin/env python3
# Copyright (c) 2026 Ekam. Upstream Libra-TTS is licensed under the Apache-2.0 license.
# Adapted from https://github.com/ekambrar100/Libra-TTS
# (libra_tts/frontend.py, libra_tts/prompt.py and libra_tts/sampling.py).

import json
import re
import unicodedata
import warnings
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

MAX_SECONDS = 20.0

ARPA_IPA = {
    "AA": "ɑ",
    "AE": "æ",
    "AH": "ʌ",
    "AO": "ɔ",
    "AW": "aʊ",
    "AY": "aɪ",
    "EH": "ɛ",
    "ER": "ɜɹ",
    "EY": "eɪ",
    "IH": "ɪ",
    "IY": "i",
    "OW": "oʊ",
    "OY": "ɔɪ",
    "UH": "ʊ",
    "UW": "u",
    "B": "b",
    "CH": "tʃ",
    "D": "d",
    "DH": "ð",
    "F": "f",
    "G": "g",
    "HH": "h",
    "JH": "dʒ",
    "K": "k",
    "L": "l",
    "M": "m",
    "N": "n",
    "NG": "ŋ",
    "P": "p",
    "R": "ɹ",
    "S": "s",
    "SH": "ʃ",
    "T": "t",
    "TH": "θ",
    "V": "v",
    "W": "w",
    "Y": "j",
    "Z": "z",
    "ZH": "ʒ",
}
UNSTRESSED = {"AH": "ə", "ER": "əɹ"}
STRESS = {"1": "ˈ", "2": "ˌ", "0": ""}
VOWELS = {
    "AA",
    "AE",
    "AH",
    "AO",
    "AW",
    "AY",
    "EH",
    "ER",
    "EY",
    "IH",
    "IY",
    "OW",
    "OY",
    "UH",
    "UW",
}
LETTER_ARPA = {
    "A": "EY",
    "B": "B IY",
    "C": "S IY",
    "D": "D IY",
    "E": "IY",
    "F": "EH F",
    "G": "JH IY",
    "H": "EY CH",
    "I": "AY",
    "J": "JH EY",
    "K": "K EY",
    "L": "EH L",
    "M": "EH M",
    "N": "EH N",
    "O": "OW",
    "P": "P IY",
    "Q": "K Y UW",
    "R": "AA R",
    "S": "EH S",
    "T": "T IY",
    "U": "Y UW",
    "V": "V IY",
    "W": "D AH B AH L Y UW",
    "X": "EH K S",
    "Y": "W AY",
    "Z": "Z IY",
}
LEX_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")
LEX_GAP = re.compile(r"[ \-‐]")
ACRONYM = re.compile(r"([A-Z]{2,6})((?:['’]?s)?)")
TAG = re.compile(r"<[^<>]{1,40}>")


def outside_tags(text: str, fn: Callable[[str], str]) -> str:
    out, p = [], 0
    for m in TAG.finditer(text):
        end = m.start()
        out += [fn(text[p:end]), m.group(0)]
        p = m.end()
    return "".join(out + [fn(text[p:])])


def arpa_to_ipa(pron: str) -> str:
    out = []
    for ph in pron.split():
        base = ph.rstrip("012")
        blen = len(base)
        st = ph[blen:]
        out.append(
            STRESS.get(st, "")
            + (UNSTRESSED[base] if st == "0" and base in UNSTRESSED else ARPA_IPA[base])
        )
    return "".join(out)


def spell_arpa(letters: str, suffix: str = "") -> str:
    out = []
    for i, c in enumerate(letters):
        ph = LETTER_ARPA[c].split()
        v = next(j for j, x in enumerate(ph) if x in VOWELS)
        out += [
            (
                x
                + ("1" if i == len(letters) - 1 and j == v else "2" if j == v else "0")
                if x in VOWELS
                else x
            )
            for j, x in enumerate(ph)
        ]
    return " ".join(out + (["Z"] if suffix else []))


def fold(word: str) -> str:
    return (
        unicodedata.normalize("NFKD", word.replace("’", "'"))
        .encode("ascii", "ignore")
        .decode()
        .lower()
    )


class EnglishLexicon:
    def __init__(self, lexicon: str, acronyms: str):
        self.acronyms: Dict[str, bool] = {}
        for line in open(acronyms, encoding="utf-8"):
            if line.strip() and not line.startswith("#"):
                name, *form = line.split()
                self.acronyms[name] = form == ["joined"]
        self.entries: Dict[tuple, List[List[str]]] = {}
        for line in open(lexicon, encoding="utf-8"):
            if not line.strip() or line.startswith("#"):
                continue
            name, arpa, case = line.rstrip("\n").split("\t")[:3]
            words = LEX_WORD.findall(name)
            key = (
                ("exact",) + tuple(words)
                if case == "exact"
                else tuple(fold(w) for w in words)
            )
            self.entries[key] = [p.split() for p in arpa.split("|")]
        self.longest = max(len(k) for k in self.entries)

    def spelled(self, word: str, text: str) -> Optional[List[str]]:
        m = ACRONYM.fullmatch(word)
        if not m or m.group(1) not in self.acronyms:
            return None
        letters = [c for c in text if c.isalpha()]
        if letters and sum(c.isupper() for c in letters) / len(letters) > 0.5:
            return None
        name, suffix = m.groups()
        if self.acronyms[name]:
            return [arpa_to_ipa(spell_arpa(name, suffix))]
        return [
            arpa_to_ipa(spell_arpa(c, suffix if i == len(name) - 1 else ""))
            for i, c in enumerate(name)
        ]

    def lookup(self, words: Sequence[str]) -> Optional[List[str]]:
        tries = [(list(words), None)]
        if re.search(r"['’]s$", words[-1]):
            tries.append((list(words[:-1]) + [words[-1][:-2]], "s"))
        for ws, suffix in tries:
            prons = self.entries.get(("exact",) + tuple(ws)) or self.entries.get(
                tuple(fold(w) for w in ws)
            )
            if prons:
                prons = [list(p) for p in prons]
                if suffix:
                    last = prons[-1][-1].rstrip("012")
                    prons[-1] += (
                        ["IH0", "Z"]
                        if last in ("S", "Z", "SH", "ZH", "CH", "JH")
                        else (["S"] if last in ("P", "T", "K", "F", "TH") else ["Z"])
                    )
                return [arpa_to_ipa(" ".join(p)) for p in prons]
        return None

    def apply(self, text: str) -> str:
        return outside_tags(text, self._apply)

    def _apply(self, text: str) -> str:
        text = re.sub(r"\blibra(\s+)tts\b", r"Libra\1TTS", text, flags=re.I)
        text = re.sub(r"\btts\b", "TTS", text, flags=re.I)
        toks, out, pos, i = list(LEX_WORD.finditer(text)), [], 0, 0
        while i < len(toks):
            for n in range(min(self.longest, len(toks) - i), 0, -1):
                end = i + n
                seq = toks[i:end]
                if all(
                    LEX_GAP.fullmatch(text[ae:bs])
                    for a, b in zip(seq, seq[1:])
                    for ae, bs in [(a.end(), b.start())]
                ):
                    ipa = self.lookup([t.group(0) for t in seq]) or (
                        self.spelled(seq[0].group(0), text) if n == 1 else None
                    )
                    if ipa:
                        break
            else:
                i += 1
                continue
            first = seq[0].start()
            out.append(text[pos:first])
            if len(seq) == 1:
                out.append(" ".join("/" + p + "/" for p in ipa))
            else:
                for j, (t, p) in enumerate(zip(seq, ipa)):
                    lo = seq[j - 1].end()
                    hi = t.start()
                    out += ([text[lo:hi]] if j else []) + ["/" + p + "/"]
            pos, i = seq[-1].end(), i + n
        return "".join(out + [text[pos:]])


NUM = re.compile(r"[０-９．]+")
HALF = {
    c: c - 0xFEE0
    for c in list(range(0xFF10, 0xFF1A))
    + list(range(0xFF21, 0xFF3B))
    + list(range(0xFF41, 0xFF5B))
}
HAN = re.compile(r"[㐀-鿿豈-﫿々]")
JA_RUN = re.compile(
    r"[぀-ヿㇰ-ㇿ㐀-鿿豈-﫿々〆〇ー0-9０-９.．,，、。・「」『』（）！？〜…%％]+"
)


def _hira(s: str) -> str:
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)


def _reading(read: str, pron: str) -> str:
    pron = pron.replace("’", "")
    if len(read) == len(pron) and all(r == p or p == "ー" for r, p in zip(read, pron)):
        return read
    return pron


def _kana_run(run: str) -> str:
    import pyopenjtalk

    nf = lambda x: unicodedata.normalize("NFKC", x)  # noqa: E731
    out, p = [], 0
    for n in pyopenjtalk.run_frontend(run):
        s = n["string"]
        q = p + len(s)
        orig = run[p:q] if p >= 0 and nf(run[p:q]) == nf(s) else None
        p = p + len(s) if orig is not None else -1
        if (HAN.search(s) or NUM.fullmatch(s)) and n["read"] not in ("", "*", "、"):
            out.append(_hira(_reading(n["read"], n["pron"])))
        else:
            out.append(orig if orig is not None else s.translate(HALF))
    return "".join(out)


def _kana_long(run: str, limit: int = 300) -> str:
    out = []
    while run:
        k = (
            len(run)
            if len(run) <= limit
            else max(run.rfind(c, 0, limit) for c in "。！？、") + 1 or limit
        )
        out.append(_kana_run(run[:k]))
        run = run[k:]
    return "".join(out)


def to_kana(text: str) -> str:
    def seg(t):
        return JA_RUN.sub(
            lambda m: (
                _kana_long(m.group(0))
                if HAN.search(m.group(0)) or re.search(r"[0-9０-９]", m.group(0))
                else m.group(0)
            ),
            t,
        )

    return outside_tags(text, seg)


def is_han_multichar(s: str) -> bool:
    return len(s) > 1 and all("一" <= c <= "鿿" for c in s)


class ChineseSplit:
    def __init__(self, path: str, tok: "Tokenizer"):
        with open(path, encoding="utf-8") as f:
            self.rare = frozenset(json.load(f)["ids"])
        self.tok, self._pieces = tok, {}

    def __call__(self, ids: Sequence[int]) -> List[int]:
        a, out = list(ids), []
        for t in a[3:-5]:
            if t in self.rare:
                if t not in self._pieces:
                    s = self.tok.token_text(t)
                    self._pieces[t] = (
                        [i for c in s for i in self.tok.piece_ids(c)]
                        if is_han_multichar(s)
                        else None
                    )
                if self._pieces[t] is not None:
                    out += self._pieces[t]
                    continue
            out.append(t)
        return a[:3] + out + a[-5:]


AR_LETTER = re.compile(r"[\u0621-\u064a\u066e-\u06d3]")
AR_MARK = re.compile(
    r"[\u0610-\u061a\u064b-\u0652\u0656-\u065f\u0670\u06d6-\u06dc\u06df-\u06e8\u06ea-\u06ed]"
)
AR_HEAVY = 0.3
AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫٬٪", "01234567890123456789.,%")
AR_ONES = [
    "صفر",
    "واحد",
    "اثنين",
    "ثلاثة",
    "أربعة",
    "خمسة",
    "ستة",
    "سبعة",
    "ثمانية",
    "تسعة",
]
AR_TENS = [
    "",
    "عشرة",
    "عشرين",
    "ثلاثين",
    "أربعين",
    "خمسين",
    "ستين",
    "سبعين",
    "ثمانين",
    "تسعين",
]
AR_HUNDREDS = [
    "",
    "مئة",
    "مئتين",
    "ثلاثمئة",
    "أربعمئة",
    "خمسمئة",
    "ستمئة",
    "سبعمئة",
    "ثمانمئة",
    "تسعمئة",
]
AR_SCALES = [
    (10**9, "مليار", "مليارين", "مليارات", "مليارًا"),
    (10**6, "مليون", "مليونين", "ملايين", "مليونًا"),
    (1000, "ألف", "ألفين", "آلاف", "ألفًا"),
]
AR_PHONE = re.compile(
    r"(?<![\w.,])(?:\+\d[\d\- ]{5,}\d|0\d{6,}|\d{2,4}(?:-\d{2,4}){2,})(?![\w])"
)
AR_TIME = re.compile(r"(?<![\w:])([01]?\d|2[0-3]):([0-5]\d)(?![\w:])")
AR_NUMBER = re.compile(
    r"(?<![A-Za-z\d.,])(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(?:\s?(%))?(?![A-Za-z\d])"
)


def _ar_below_1000(n: int) -> List[str]:
    h, r = divmod(n, 100)
    words = [AR_HUNDREDS[h]] if h else []
    if r == 11:
        words.append("أحد عشر")
    elif r == 12:
        words.append("اثني عشر")
    elif 13 <= r <= 19:
        words.append(AR_ONES[r - 10] + " عشر")
    elif r:
        t, u = divmod(r, 10)
        words += [AR_ONES[u]] * bool(u) + [AR_TENS[t]] * bool(t)
    return words


def arabic_number(n: int) -> str:
    if n == 0:
        return AR_ONES[0]
    words = []
    for size, one, two, few, many in AR_SCALES:
        m, n = divmod(n, size)
        if m == 1:
            words.append(one)
        elif m == 2:
            words.append(two)
        elif m:
            noun = few if 3 <= m % 100 <= 10 else many if m % 100 > 10 else one
            words.append(" و".join(_ar_below_1000(m)) + " " + noun)
    words += _ar_below_1000(n)
    return " و".join(words)


def arabic_numbers(text: str) -> str:
    text = text.translate(AR_DIGITS)

    def phone(m):
        d = re.sub(r"\D", "", m.group(0))
        if len(d) < 9 and m.group(0)[0] not in "+0":
            return m.group(0)
        return " ".join(AR_ONES[int(x)] for x in d)

    def time(m):
        h, mi = int(m.group(1)), int(m.group(2))
        tail = (
            ""
            if mi == 0
            else (
                " والربع"
                if mi == 15
                else " والنصف" if mi == 30 else f" و{arabic_number(mi)} دقيقة"
            )
        )
        return arabic_number(h) + tail

    def number(m):
        whole = m.group(1).replace(",", "")
        if len(whole) > 12:
            return " ".join(AR_ONES[int(d)] for d in whole)
        out = arabic_number(int(whole))
        if m.group(2):
            frac = m.group(2)
            out += " فاصلة " + (
                " ".join(AR_ONES[int(d)] for d in frac)
                if len(frac) > 3 or frac.startswith("0")
                else arabic_number(int(frac))
            )
        return out + (" بالمئة" if m.group(3) else "")

    return AR_NUMBER.sub(number, AR_TIME.sub(time, AR_PHONE.sub(phone, text)))


SCRIPTS = [
    ("ja", re.compile(r"[぀-ヿ]")),
    ("ko", re.compile(r"[가-힯ᄀ-ᇿ]")),
    ("zh", HAN),
    ("hi", re.compile(r"[ऀ-ॣ०-ॿ]")),
    ("pa", re.compile(r"[਀-੿]")),
    ("bn", re.compile(r"[ঀ-৿]")),
    ("ur", re.compile(r"[ٹڈڑںےۓہھ]")),
    ("ar", re.compile(r"[؀-ۿ]")),
    ("ru", re.compile(r"[Ѐ-ӿ]")),
]
ABBREV = {
    "mr",
    "mrs",
    "ms",
    "dr",
    "st",
    "prof",
    "sr",
    "jr",
    "vs",
    "etc",
    "e.g",
    "i.e",
    "no",
    "fig",
    "vol",
    "mt",
    "approx",
}
SENT = re.compile(r".+?(?:[.!?…]+[\"'”’)\]]*(?=\s|$)|[。！？؟।॥]+[」』”’)）]*|$)", re.S)


def arabic(text: str) -> str:
    def sentence(m):
        s = m.group(0)
        if len(AR_MARK.findall(s)) > AR_HEAVY * max(1, len(AR_LETTER.findall(s))):
            s = unicodedata.normalize("NFC", s).replace("ٱ", "ا")
            s = AR_MARK.sub("", s).replace("ـ", "")
        return s

    return arabic_numbers(SENT.sub(sentence, text))


def detect_language(text: str) -> str:
    for lang, rx in SCRIPTS:
        if rx.search(text):
            return lang
    return "en"


def _abbrev_end(s: str) -> bool:
    if not s.endswith("."):
        return False
    w = s.rsplit(None, 1)[-1][:-1]
    return (
        (len(w) == 1 and w.isupper())
        or w.lower() in ABBREV
        or ("." in w and all(len(x) == 1 for x in w.split(".")))
    )


def sentences(text: str) -> List[str]:
    out: List[str] = []
    for m in SENT.finditer(text.strip()):
        s = m.group(0).strip()
        if s and out and _abbrev_end(out[-1]):
            out[-1] += " " + s
        elif s:
            out.append(s)
    return out


LATIN = re.compile(r"[A-Za-zÀ-ɏ]")


def sentence_language(s: str, ja: bool = False, ur: bool = False) -> Optional[str]:
    sc = dict(SCRIPTS)
    n = {
        lang: len(sc[lang].findall(s)) for lang in ("ko", "hi", "pa", "bn", "ar", "ru")
    }
    kana = len(sc["ja"].findall(s))
    n["ja" if kana or ja else "zh"] = kana + len(HAN.findall(s))
    n["en"] = len(LATIN.findall(s))
    lang = max(n, key=n.get)
    if not n[lang]:
        return None
    return "ur" if lang == "ar" and ur else lang


def language_runs(text: str) -> List[Tuple[str, str]]:
    sc = dict(SCRIPTS)
    ja, ur = bool(sc["ja"].search(text)), bool(sc["ur"].search(text))
    runs: List[list] = []
    lead: List[str] = []
    for line in text.splitlines():
        for s in sentences(line):
            lang = sentence_language(s, ja, ur)
            if lang is None and not runs:
                lead.append(s)
            elif runs and lang in (None, runs[-1][0]):
                runs[-1][1].append(s)
            else:
                runs.append([lang, lead + [s]])
                lead = []
    if len(runs) <= 1:
        return (
            [(runs[0][0] if runs else detect_language(text), text)]
            if text.strip()
            else []
        )
    return [(lang, ("" if lang in ("ja", "zh") else " ").join(p)) for lang, p in runs]


def _pieces(s: str, budget: int) -> List[str]:
    if len(s) <= budget:
        return [s]
    parts = [p for p in re.split(r"(?<=[，、；：])\s*|(?<=[,;:])(?!\d)\s*", s) if p]
    if len(parts) == 1:
        words = s.split(" ") if " " in s else list(s)
        joiner = " " if " " in s else ""
        parts, cur = [], ""
        for w in words:
            if cur and len(cur) + len(w) + 1 > budget:
                parts.append(cur)
                cur = w
            else:
                cur = cur + joiner + w if cur else w
        return parts + ([cur] if cur else [])
    out = []
    for p in parts:
        out += _pieces(p, budget) if len(p) > budget else [p]
    return out


def split_utterances(
    text: str, chars_per_second: float, max_seconds: float = MAX_SECONDS
) -> List[str]:
    budget = max(20, int(chars_per_second * max_seconds))
    units = [p for s in sentences(text) for p in _pieces(s, budget)]
    out, cur = [], ""
    for u in units:
        sep = "" if re.match(r"[぀-ヿ㐀-鿿]", u) else " "
        if cur and len(cur) + len(sep) + len(u) > budget:
            out.append(cur)
            cur = u
        else:
            cur = cur + sep + u if cur else u
    return out + ([cur] if cur else [])


class Tokenizer:
    def __init__(self, tokenizer_json: str):
        from tokenizers import Tokenizer as HFTokenizer

        self.tok = HFTokenizer.from_file(tokenizer_json)

    def encode(self, text: str) -> List[int]:
        return self.tok.encode(
            f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n",
            add_special_tokens=False,
        ).ids

    def encode_style(self, instruction: str) -> List[int]:
        return self.tok.encode(
            f"<|im_start|>user\n{instruction}<|im_end|>\n", add_special_tokens=False
        ).ids

    def token_text(self, t: int) -> str:
        return self.tok.decode([t])

    def piece_ids(self, s: str) -> List[int]:
        return self.tok.encode(s, add_special_tokens=False).ids


@dataclass
class Prompt:
    text_ids: np.ndarray
    text_mask: np.ndarray
    codec_ids: np.ndarray
    codec_mask: np.ndarray

    def __len__(self) -> int:
        return int(self.text_ids.shape[0])


def build_prompt(
    cfg, ids: Sequence[int], voice: str, lang: str, style_ids=None
) -> Prompt:
    T, C = cfg["tokens"], cfg["codec_ids"]
    a = list(ids)
    assert a[0] == T["im_start"] and a[-5] == T["im_end"], "unexpected template"
    role, text = list(style_ids or []) + a[:3], a[3:-5]
    lang_id = cfg["languages"][lang]["id"]
    codec_ctrl = [
        C["think"],
        C["think_bos"],
        lang_id,
        C["think_eos"],
        next(v["id"] for v in cfg["voices"] if v["name"] == voice),
        C["pad"],
    ]
    text_ctrl = [T["tts_pad"]] * (len(codec_ctrl) - 1) + [T["tts_bos"]]
    t_ids = role + text_ctrl + text + [T["tts_eos"], T["tts_pad"]]
    c_ids = [0] * len(role) + codec_ctrl + [C["pad"]] * (len(text) + 1) + [C["bos"]]
    c_mask = [False] * len(role) + [True] * (len(c_ids) - len(role))
    return Prompt(
        np.array(t_ids, np.int32),
        np.ones(len(t_ids), bool),
        np.array(c_ids, np.int32),
        np.array(c_mask, bool),
    )


K_SEED, K_STEP, K_GROUP, K_TOK = 0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D, 0x27D4EB2F
M32 = 0xFFFFFFFF


def _fmix32(h: np.ndarray) -> np.ndarray:
    h = h ^ (h >> np.uint32(16))
    h = h * np.uint32(0x85EBCA6B)
    h = h ^ (h >> np.uint32(13))
    h = h * np.uint32(0xC2B2AE35)
    return h ^ (h >> np.uint32(16))


def hash_uniform(seed: int, frame: int, group: int, n_tok: int) -> np.ndarray:
    with np.errstate(over="ignore"):
        h = np.array(
            [(seed * K_SEED + frame * K_STEP + group * K_GROUP) & M32], np.uint32
        )
        h = _fmix32(h)
        h = _fmix32(h ^ (np.arange(n_tok, dtype=np.uint32) * np.uint32(K_TOK)))
        h = _fmix32(h + np.uint32(0x6A09E667))
    return ((h >> np.uint32(8)).astype(np.float32) + 0.5) / float(1 << 24)


def top_k_mask(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 0 or k >= x.shape[-1]:
        return x
    kth = np.partition(x, -k)[-k]
    return np.where(x < kth, -np.inf, x)


def sample(x: np.ndarray, seed: int, frame: int, group: int) -> int:
    u = hash_uniform(seed, frame, group, x.shape[-1])
    with np.errstate(divide="ignore", invalid="ignore"):
        y = x - np.log(-np.log(u))
    return int(np.argmax(np.where(np.isnan(y), -np.inf, y)))


def first_code(
    logits: np.ndarray, seen: np.ndarray, frame: int, s: dict, eos: int, suppressed
) -> np.ndarray:
    x = logits.astype(np.float32)
    if s["repetition_penalty"] != 1.0:
        x = np.where(
            seen,
            np.where(x < 0, x * s["repetition_penalty"], x / s["repetition_penalty"]),
            x,
        )
    keep = x[eos] if frame >= s["min_new_frames"] else -np.inf
    lo, hi = suppressed
    x[lo:hi] = -np.inf
    x[eos] = keep
    return top_k_mask(x / s["temperature"], s["top_k"])


def residual_code(logits: np.ndarray, s: dict) -> np.ndarray:
    return top_k_mask(logits.astype(np.float32) / s["sub_temperature"], s["sub_top_k"])


class FrontEnd:
    def __init__(self, model_dir: str, cfg: dict, tok: Tokenizer):
        import os

        self.cfg, self.tok = cfg, tok
        self.en = EnglishLexicon(
            os.path.join(model_dir, "frontend", "en_lexicon.tsv"),
            os.path.join(model_dir, "frontend", "en_acronyms.txt"),
        )
        self.zh = ChineseSplit(
            os.path.join(model_dir, "frontend", "zh_rare_tokens.json"), tok
        )
        self._kana: Optional[Callable[[str], str]] = None

    def kana(self, text: str) -> str:
        if self._kana is None:
            try:
                import pyopenjtalk  # noqa: F401

                self._kana = to_kana
            except ImportError:
                warnings.warn(
                    "pyopenjtalk is not installed: Japanese is read as written, with more kanji misreadings",
                    stacklevel=2,
                )
                self._kana = lambda s: s
        return self._kana(text)

    def utterances(self, text: str, lang: str) -> List[str]:
        cps = self.cfg["languages"][lang]["chars_per_second"]
        unknown = {t for t in TAG.findall(text) if t not in self.cfg.get("tags", [])}
        if unknown:
            warnings.warn(
                f"tags the model was not trained on: {' '.join(sorted(unknown))}",
                stacklevel=3,
            )
        text = re.sub(r"(<[^<>]{1,40}>)(?=\S)", r"\1 ", text)
        if lang == "ar":
            text = arabic(text)
        out = []
        for u in split_utterances(
            " ".join(text.split()) if lang not in ("ja", "zh") else text.strip(), cps
        ):
            out.append(
                self.en.apply(u)
                if lang == "en"
                else self.kana(u) if lang == "ja" else u
            )
        return out

    def encode(self, utterance: str, lang: str) -> List[int]:
        ids = self.tok.encode(utterance)
        return self.zh(ids) if lang == "zh" else ids
