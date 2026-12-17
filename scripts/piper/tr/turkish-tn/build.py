#!/usr/bin/env python3
# Copyright    2026  Doruk Dumlu
"""Build Turkish rule FSTs for sherpa-onnx --tts-rule-fsts.

Turkish text normalization for Piper/VITS models that use lexicon-tr.txt,
written in pynini only. The rules read numbers, money, percentages, dates,
times, phone numbers, codes with leading zeros, digit groups (IBAN, tracking
numbers), ordinals, Roman numeral ordinals, units and common abbreviations.
They spell acronyms with Turkish letter names (KDV -> ka de ve) and lowercase
I to dotless ı, so that the lexicon lookup, which is not Turkish-aware, finds
IŞIK as ışık.

A suffix written after a number with an apostrophe is kept (3'te -> üç'te):
sherpa-onnx looks up "üç" and "te" separately and reads them as one word, and
the writer already chose the suffix to match the number. When a symbol is read
as a word (TL -> lira), the suffix is changed to match the new word
(100 TL'ye -> yüz lira'ya).

Digits that no rule matches are still read (as a number, or digit by digit
after a leading zero), because sherpa-onnx skips words that are not in the
lexicon.

The rules are written as six FSTs that sherpa-onnx applies in order. A single
rewrite over all of them does not build in reasonable memory.

Install dependency:
  pip install pynini -f https://csukuangfj.github.io/pynini/download.html --no-index

Usage:
  python3 build.py --output-dir turkish-tn
  # then pass the printed list to --tts-rule-fsts
"""

import argparse
import pathlib
import unicodedata

import pynini
from pynini.lib import byte, pynutil

ONES = ["", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"]
TENS = [
    "",
    "on",
    "yirmi",
    "otuz",
    "kırk",
    "elli",
    "altmış",
    "yetmiş",
    "seksen",
    "doksan",
]
DIGIT_NAMES = ["sıfır"] + ONES[1:]
MONTHS = [
    "ocak", "şubat", "mart", "nisan", "mayıs", "haziran",
    "temmuz", "ağustos", "eylül", "ekim", "kasım", "aralık",
]  # fmt: skip
SCALES = [(10**9, "milyar"), (10**6, "milyon"), (1000, "bin")]

VOWELS = "aeıioöuü"
BACK_VOWELS = "aıou"
LOWER = "abcçdefgğhıijklmnoöprsştuüvyzqwxâîû"
UPPER = "ABCÇDEFGĞHIİJKLMNOÖPRSŞTUÜVYZQWX"

ORDINAL_LAST = {
    "bir": "birinci", "iki": "ikinci", "üç": "üçüncü", "dört": "dördüncü",
    "beş": "beşinci", "altı": "altıncı", "yedi": "yedinci", "sekiz": "sekizinci",
    "dokuz": "dokuzuncu", "on": "onuncu", "yirmi": "yirminci", "otuz": "otuzuncu",
    "kırk": "kırkıncı", "elli": "ellinci", "altmış": "altmışıncı",
    "yetmiş": "yetmişinci", "seksen": "sekseninci", "doksan": "doksanıncı",
    "yüz": "yüzüncü", "bin": "bininci", "milyon": "milyonuncu",
}  # fmt: skip

# Turkish letter names for spelled acronyms. K is "ka" as agents say it.
LETTER_NAMES = {
    "A": "a", "B": "be", "C": "ce", "Ç": "çe", "D": "de", "E": "e", "F": "fe",
    "G": "ge", "Ğ": "yumuşak ge", "H": "he", "I": "i", "İ": "i", "J": "je",
    "K": "ka", "L": "le", "M": "me", "N": "ne", "O": "o", "Ö": "ö", "P": "pe",
    "R": "re", "S": "se", "Ş": "şe", "T": "te", "U": "u", "Ü": "ü", "V": "ve",
    "Y": "ye", "Z": "ze", "Q": "kü", "W": "ve", "X": "iks",
}  # fmt: skip

UNITS = {
    "km": "kilometre", "m": "metre", "cm": "santimetre", "mm": "milimetre",
    "kg": "kilogram", "gr": "gram", "g": "gram", "lt": "litre", "ml": "mililitre",
    "dk": "dakika", "sn": "saniye", "GB": "ge be", "MB": "me be", "TB": "te be",
    "km/s": "kilometre bölü saat", "km/h": "kilometre bölü saat", "°C": "derece",
    "Hz": "he ze", "kHz": "ka he ze", "MHz": "me he ze", "GHz": "ge he ze",
    "m2": "metrekare", "m²": "metrekare", "m3": "metreküp", "m³": "metreküp",
}  # fmt: skip

ABBREVIATIONS = {
    "Dr.": "doktor", "Prof.": "profesör", "Doç.": "doçent", "Av.": "avukat",
    "Cad.": "caddesi", "Sok.": "sokağı", "Mah.": "mahallesi", "Apt.": "apartmanı",
    "Sk.": "sokağı", "Cd.": "caddesi", "Mh.": "mahallesi", "Blv.": "bulvarı",
    "Bulv.": "bulvarı", "SK.": "sokağı", "SOK.": "sokağı",
    "CAD.": "caddesi", "MAH.": "mahallesi", "APT.": "apartmanı",
    "No.": "numara", "No:": "numara", "vb.": "ve benzeri", "vs.": "vesaire",
    "Tel:": "telefon", "Tel.": "telefon", "Sn.": "sayın", "A.Ş.": "anonim şirketi",
    "Ltd.": "limited", "Şti.": "şirketi", "Hz.": "hazreti", "M.Ö.": "milattan önce",
    "M.S.": "milattan sonra", "Op.": "operatör", "Uzm.": "uzman", "Bkz.": "bakınız",
    "bkz.": "bakınız",
}  # fmt: skip


def words(n: int) -> str:
    """Turkish cardinal for 0 <= n < 10**12."""
    if n == 0:
        return "sıfır"
    out = []
    for value, name in SCALES:
        q, n = divmod(n, value)
        if q:
            if not (q == 1 and name == "bin"):
                out.append(words(q))
            out.append(name)
    h, n = divmod(n, 100)
    if h:
        if h > 1:
            out.append(ONES[h])
        out.append("yüz")
    t, o = divmod(n, 10)
    if t:
        out.append(TENS[t])
    if o:
        out.append(ONES[o])
    return " ".join(out)


def ordinal_words(n: int) -> str:
    w = words(n).split(" ")
    w[-1] = ORDINAL_LAST[w[-1]]
    return " ".join(w)


def add_suffix(word: str, case: str) -> str:
    """Ablative (-dAn) or dative (-(y)A) of a number word, written with an apostrophe."""
    v = next(c for c in reversed(word) if c in VOWELS)
    a = "a" if v in BACK_VOWELS else "e"
    if case == "abl":
        d = "t" if word[-1] in "çfhkpsşt" else "d"
        return f"{word}'{d}{a}n"
    return f"{word}'{'y' if word[-1] in VOWELS else ''}{a}"


def sm(pairs):
    return pynini.string_map(pairs).optimize()


def u(chars):
    return pynini.union(*[pynini.accep(c) for c in chars]).optimize()


def build_cardinal():
    """0 .. 999.999.999.999, digits grouped by '.' or not grouped at all."""
    lead = {
        k: sm([(str(n), words(n * 1000**k)) for n in range(1, 1000)]) for k in range(4)
    }
    tail = {
        k: sm(
            [(f"{n:03d}", " " + words(n * 1000**k) if n else "") for n in range(1000)]
        )
        for k in range(3)
    }

    def grouped(sep):
        out = lead[0]
        for k in range(1, 4):
            g = lead[k]
            for j in range(k - 1, -1, -1):
                g = g + pynutil.delete(sep) + tail[j] if sep else g + tail[j]
            out |= g
        return out

    zero = pynini.cross("0", "sıfır")
    dotted = grouped(".")
    plain = (lead[0] | lead[1] + tail[0] | lead[2] + tail[1] + tail[0]).optimize()
    # Plain digit runs up to 7 digits (1250, 2450, 1000000); longer runs are codes.
    return (zero | dotted | plain).optimize(), plain


def build_digits():
    """Read each digit: codes with leading zeros, long digit runs."""
    one = sm([(str(d), DIGIT_NAMES[d]) for d in range(10)])
    return (one + (pynutil.insert(" ") + one).star).optimize(), one


def build_normalizer():
    sigma = byte.BYTE.star
    digit = byte.DIGIT
    cardinal, plain_cardinal = build_cardinal()
    digits, one_digit = build_digits()
    letters = u(LOWER).plus
    keep_suffix = (pynini.accep("'") + letters).ques
    space = pynini.accep(" ")

    # Codes: a leading zero, or 8+ digits without separators.
    lead_zero = pynini.accep("0") + digit.plus
    long_run = pynini.closure(digit, 8)
    code = ((lead_zero | long_run) @ digits) + keep_suffix

    # Decimals with a comma (Turkish) or a dot followed by 1-2 digits.
    # Fraction digits are read as a number after any leading zeros: 0,05 -> sıfır virgül sıfır beş.
    frac = (
        pynini.cross("0", "sıfır ").star
        + (pynini.difference(byte.DIGIT, "0") + pynini.closure(digit, 0, 3))
        @ plain_cardinal
    ).optimize()
    decimal = (
        cardinal + pynini.cross(",", " virgül ") + frac
        | plain_cardinal
        + pynini.cross(".", " virgül ")
        + pynini.closure(digit, 1, 2) @ frac
    ).optimize()
    # 35,00 is read as 35.
    number = (decimal | cardinal).optimize()
    # 35,00 is read as 35, but not before a suffix written for "sıfır" (35,00'dan).
    whole = cardinal + pynutil.delete(",00")

    # Percent: %3,5  % 3,5  3,5%
    percent = (
        pynini.cross("%", "yüzde ") + pynutil.delete(space.ques) + number
        | pynutil.insert("yüzde ") + number + pynutil.delete(space.ques + "%")
    ) + keep_suffix

    # Money. Suffixes after TL are re-harmonized from "te le" to lira/kuruş.
    to_back = sm([("e", "a"), ("i", "ı"), ("ö", "o"), ("ü", "u")]) | u(
        [c for c in LOWER if c not in "eiöü"]
    )
    to_lira = (pynini.accep("'") + to_back.plus).optimize()
    to_kurus = sm([("'ye", "'a"), ("'yi", "'u"), ("'nin", "'un"), ("'de", "'ta"),
                   ("'den", "'tan"), ("'lik", "'luk"), ("'dir", "'tur"), ("'yle", "'la"),
                   ("'si", "'u")])  # fmt: skip
    tl = pynini.union(" TL", "TL", " tl", " ₺", "₺")
    kurus = sm(
        [(f"{n:02d}", words(n)) for n in range(1, 100)]
        + [(str(n), words(10 * n)) for n in range(1, 10)]
    )
    lira = pynutil.insert(" lira")
    lira_only = cardinal + pynutil.delete(tl) + lira + to_lira.ques
    lira_zero = (
        cardinal
        + pynutil.delete(pynini.union(",00", ".00"))
        + pynutil.delete(tl)
        + lira
        + to_lira.ques
    )
    lira_kurus = (
        cardinal
        + pynini.cross(pynini.union(",", "."), " lira ")
        + kurus
        + pynutil.delete(tl)
        + pynutil.insert(" kuruş")
        + to_kurus.ques
    )
    lira_prefix = (
        pynutil.delete("₺") + pynutil.delete(space.ques) + (number | whole) + lira
    )
    currency = {"$": "dolar", "€": "avro", "£": "sterlin"}
    foreign = pynini.union(
        *[
            pynutil.delete(sym) + (number | whole) + pynutil.insert(f" {name}")
            | (number | whole)
            + pynutil.delete(space.ques + sym)
            + pynutil.insert(f" {name}")
            for sym, name in currency.items()
        ]
    )
    codes = sm(
        [(" USD", " dolar"), (" EUR", " avro"), (" GBP", " sterlin"), (" TRY", " lira")]
    )
    kurus_only = (
        pynutil.delete(pynini.union("0,", "0."))
        + kurus
        + pynutil.delete(tl)
        + pynutil.insert(" kuruş")
        + to_kurus.ques
    )
    money = (
        pynini.cross("-", "eksi ").ques
        + pynini.union(
            lira_only,
            lira_kurus,
            pynutil.add_weight(lira_zero, -1),
            pynutil.add_weight(kurus_only, -1),
            lira_prefix,
            foreign,
            (number | whole) + codes,
        )
    ).optimize()

    # Dates: DD.MM.YYYY, DD/MM/YYYY, YYYY-MM-DD.
    day = sm(
        [(f"{d:02d}", words(d)) for d in range(1, 32)]
        + [(str(d), words(d)) for d in range(1, 10)]
    )
    month = sm(
        [(f"{m:02d}", MONTHS[m - 1]) for m in range(1, 13)]
        + [(str(m), MONTHS[m - 1]) for m in range(1, 10)]
    )
    year = sm([(str(y), words(y)) for y in range(1000, 2200)])
    sep = pynini.union(".", "/")
    dmy = day + pynini.cross(sep, " ") + month + pynini.cross(sep, " ") + year
    # YYYY-MM-DD is read day first.
    iso_day = sm([(f"{d:02d}", words(d)) for d in range(1, 32)])
    iso = pynini.union(
        *[
            pynutil.delete(f"{y}-{m:02d}-")
            + iso_day
            + pynutil.insert(f" {MONTHS[m - 1]} {words(y)}")
            for y in range(1990, 2061)
            for m in range(1, 13)
        ]
    )
    dash_any = pynini.union("-", "–", " - ", " – ")
    date = (
        (dmy | iso) + (pynini.cross(dash_any, " ile ") + (dmy | iso)).ques + keep_suffix
    ).optimize()

    # Times: HH:MM; HH.MM only after "saat" or before an apostrophe suffix.
    def time_reading(h, m):
        if m == 0:
            return words(h)
        return f"{words(h)} {words(m) if m >= 10 else 'sıfır ' + words(m)}"

    clock_pairs, abl_pairs, dat_pairs = [], [], []
    for h in range(24):
        for m in range(60):
            r = time_reading(h, m)
            head, last = r.rsplit(" ", 1) if " " in r else ("", r)
            for hs in {f"{h:02d}", str(h)}:
                key = f"{hs}:{m:02d}"
                clock_pairs.append((key, r))
                abl_pairs.append(
                    (key, (head + " " if head else "") + add_suffix(last, "abl"))
                )
                dat_pairs.append(
                    (key, (head + " " if head else "") + add_suffix(last, "dat"))
                )
    clock_pairs += [("24:00", words(24))]
    abl_pairs += [("24:00", "yirmi " + add_suffix("dört", "abl"))]
    dat_pairs += [("24:00", "yirmi " + add_suffix("dört", "dat"))]
    clock = sm(clock_pairs)
    clock_dot = sm([(k.replace(":", "."), v) for k, v in clock_pairs])
    dash = pynini.union("-", "–", " - ", " – ")
    abl_dot = sm([(k.replace(":", "."), v) for k, v in abl_pairs])
    dat_dot = sm([(k.replace(":", "."), v) for k, v in dat_pairs])
    time_range = (
        sm(abl_pairs) + pynini.cross(dash, " ") + sm(dat_pairs)
        | abl_dot + pynini.cross(dash, " ") + dat_dot
    )
    any_clock = clock | clock_dot
    time_range |= (
        any_clock
        + pynini.cross(dash, " ile ")
        + any_clock
        + pynini.accep(" ara")
        + u(LOWER).star
    )
    # A two-digit HH.MM on its own is a time only in "09.00 ile 17.00"; elsewhere it is
    # as often a price or a day.month (01.01 itibarıyla).
    two_digit_hour = pynini.closure(digit, 2, 2) + "." + pynini.closure(digit, 2, 2)
    clock_dot2 = (
        pynini.intersect(two_digit_hour, pynini.project(clock_dot, "input")) @ clock_dot
    )
    time_range |= clock_dot2 + pynini.accep(" ile ") + clock_dot2
    time_ = (clock + keep_suffix) | (clock_dot + pynini.accep("'") + letters)

    # Phone numbers: 0XXX XXX XX XX, 0XXX-XXX-XX-XX, read in groups.
    def group(n):
        # A group with a leading zero is read digit by digit.
        return (
            pynini.closure(digit, n, n)
            @ (
                (pynini.accep("0") + pynini.closure(digit, n - 1, n - 1)) @ digits
                | pynini.difference(pynini.closure(digit, n, n), "0" + digit.star)
                @ plain_cardinal
            )
        ).optimize()

    area = pynini.closure(digit, 3, 3) @ plain_cardinal
    first = (
        pynini.cross("0", "sıfır ") + area
        | pynini.cross(pynini.union("0(", "(0"), "sıfır ") + area + pynutil.delete(")")
        | pynini.cross(pynini.union("+90 ", "+90"), "artı doksan, ") + area
        | pynini.cross("+90 (", "artı doksan, ") + area + pynutil.delete(")")
    )
    psep = pynini.cross(pynini.union(" ", "-"), ", ")
    phone = (
        first + psep + group(3) + psep + group(2) + psep + group(2)
        | first + psep + group(3) + psep + group(2) + pynutil.insert(", ") + group(2)
    ) + keep_suffix

    # Digit groups (tracking numbers, IBAN): 3+ groups of 2-4 digits, read digit by digit.
    dgroup = pynini.closure(digit, 1, 4) @ digits
    groups = (
        dgroup
        + pynini.cross(" ", ", ")
        + dgroup
        + (pynini.cross(" ", ", ") + dgroup).plus
    )
    iban = (
        pynini.cross("TR", "te re ")
        + pynini.closure(digit, 2, 2) @ digits
        + (pynini.cross(" ", ", ") + dgroup).plus
    )
    # YYYY-NNNNN… policy and file numbers.
    year_id = (
        pynini.closure(digit, 4, 4) @ plain_cardinal
        + pynini.cross("-", ", ")
        + pynini.closure(digit, 5) @ digits
    )

    # Ranges "5-6 kişi".
    small = sm([(str(n), words(n)) for n in [*range(0, 1000), *range(1900, 2100)]])
    num_range = small + pynini.cross(pynini.union("-", "–"), " ") + small + keep_suffix

    negative = pynini.cross("-", "eksi ") + number
    unit = sm([(k, v) for k, v in UNITS.items()])
    measure = (
        pynini.cross("-", "eksi ").ques
        + number
        + pynini.cross(space.ques, " ")
        + unit
        + keep_suffix
    )

    plain_number = number + keep_suffix | whole

    boundary = build_boundaries()
    left = pynini.union(
        pynini.difference(boundary, pynini.union(".", ",", "/", ":", "-", "'")),
        "[BOS]",
    ).optimize()
    not_digit = pynini.difference(byte.BYTE, digit)
    right = pynini.union(
        pynini.difference(boundary, pynini.union(".", ",", "/", ":", "-", "'")),
        "[EOS]",
        "." + not_digit,
        "." + pynini.accep("[EOS]"),
        "," + not_digit,
        "," + pynini.accep("[EOS]"),
        ":" + not_digit,
        "-" + not_digit,
    ).optimize()
    # Each input byte a rule consumes costs -1, so the reading that covers the most text wins
    # (one IBAN, not an IBAN prefix plus a digit group); the small rule weight breaks ties.
    per_byte = pynini.closure(pynutil.add_weight(byte.BYTE, -1)).optimize()

    def rewrite(*weighted):
        graph = pynini.union(
            *[pynutil.add_weight(per_byte @ f, w / 10) for f, w in weighted]
        ).optimize()
        return pynini.cdrewrite(graph, left, right, sigma).optimize()

    # Separate passes, longest patterns first. One rewrite over all of them does not build:
    # the digit loops in codes, groups and plain numbers overlap.
    codes_pass = rewrite(
        (iban, -5), (phone, -4), (groups, -2), (year_id, -2), (code, -1)
    )
    datetime_pass = rewrite((date, -3), (time_range, -2), (time_, -1))
    amounts_pass = rewrite((money, -3), (percent, -2), (measure, -1))
    numbers_pass = rewrite((num_range, -2), (negative, -1.5), (plain_number, -1))

    # "saat 14.30" without a suffix.
    dot_time = pynini.cdrewrite(
        clock_dot, pynini.union("saat ", "Saat "), right, sigma
    ).optimize()
    # Number ranges: "5-10 dk" -> "5 10 dk" (beş on dakika); amounts with dot groups or
    # decimals get "ile": "25.000-35.000 TL" -> yirmi beş bin ile otuz beş bin lira.
    # Plain 4+ digit runs (1234-5678) are ids and are left alone.
    small_digits = pynini.union(
        pynini.difference(byte.DIGIT, "0") + pynini.closure(digit, 0, 2), "0"
    )
    grouped = (
        pynini.closure(digit, 1, 3)
        + (pynini.accep(".") + pynini.closure(digit, 3, 3)).plus
    )
    num_token = pynini.union(
        small_digits,
        grouped,
        (small_digits | grouped) + "," + pynini.closure(digit, 1, 4),
    )
    hyphen = pynini.union("-", "–")
    small_pair = small_digits + hyphen + small_digits
    ranges = pynini.cdrewrite(
        pynutil.add_weight(small_digits + pynini.cross(hyphen, " ") + small_digits, -1)
        | pynini.difference(num_token + hyphen + num_token, small_pair).optimize()
        @ pynini.cdrewrite(pynini.cross(hyphen, " ile "), "", "", sigma),
        left,
        right,
        sigma,
    ).optimize()

    # Ordinals: "3. taksit" when a lower-case word follows; Roman "II. Dünya" before any letter.
    ordinal = sm([(f"{n}.", ordinal_words(n)) for n in range(1, 1000)])
    ord_rule = pynini.cdrewrite(ordinal, left, " " + u(LOWER), sigma).optimize()
    roman_pairs = []
    for n in range(1, 40):
        rem, s = n, ""
        for v, sym in ((10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")):
            while rem >= v:
                s += sym
                rem -= v
        roman_pairs.append((f"{s}.", ordinal_words(n)))
    roman_rule = pynini.cdrewrite(
        sm(roman_pairs), left, " " + u(LOWER + UPPER), sigma
    ).optimize()
    upper_suffix = pynini.cdrewrite(
        "'"
        + sm(
            [(c, "ı" if c == "I" else "i" if c == "İ" else c.lower()) for c in UPPER]
        ).plus,
        digit,
        pynini.union(boundary, "[EOS]"),
        sigma,
    ).optimize()

    not_letter = pynini.union(u(' ("«“'), digit, "[BOS]")
    after_tl = pynini.union(u(' .,;:!?)"»”'), "[EOS]")
    tl_rule = pynini.cdrewrite(
        pynini.cross(pynini.union("TL", "tl"), "lira") + to_lira.ques,
        not_letter,
        after_tl,
        sigma,
    ).optimize()

    nbsp = pynini.cdrewrite(
        pynini.cross(pynini.union("\u00a0", "\u202f"), " "), "", "", sigma
    )

    abbr = sm([(k, v) for k, v in ABBREVIATIONS.items()])
    abbr_rule = (
        pynini.cdrewrite(abbr, left, pynini.union(" ", "[EOS]"), sigma)
        @ pynini.cdrewrite(
            sm([("No:", "numara "), ("No.", "numara "), ("NO:", "numara ")]),
            left,
            digit,
            sigma,
        )
    ).optimize()

    # Remaining digits: a run without a leading zero is a number (24:7, I-22), any other run is
    # read digit by digit; a dot between digits is "nokta" (2.0.3).
    not_digit_ctx = pynini.union(not_digit, "[BOS]", "[EOS]")
    run = pynini.difference(
        pynini.closure(digit, 1, 7), "0" + digit.plus
    ) @ plain_cardinal | pynutil.add_weight(digit.plus @ digits, 1)
    leftover = pynini.cdrewrite(
        pynini.cross(".", " nokta "), digit, digit, sigma
    ) @ pynini.cdrewrite(
        pynutil.insert(" ") + run + pynutil.insert(" "),
        not_digit_ctx,
        not_digit_ctx,
        sigma,
    )
    symbols = pynini.cdrewrite(
        sm(
            [
                ("%", " yüzde "),
                ("&", " ve "),
                ("+", " artı "),
                ("=", " eşittir "),
                ("@", " et "),
            ]
        ),
        "",
        "",
        sigma,
    )

    acronyms, casing = build_acronyms_and_casing(sigma)

    whitespace = pynini.union(" ", "\t", "\r", "\n")
    plain = pynini.difference(byte.BYTE, whitespace)
    collapse = (
        pynutil.delete(whitespace.star)
        + plain.star
        + (pynini.cross(whitespace.plus, " ") + plain.plus).star
        + pynutil.delete(whitespace.star)
    ).optimize()
    # Text like "beş ," after a leftover digit: drop the space before punctuation.
    tidy = pynini.cdrewrite(pynutil.delete(" "), "", u(".,;:!?"), sigma).optimize()

    return [
        (
            "ordinals",
            (nbsp @ upper_suffix @ roman_rule @ ord_rule).optimize(),
        ),
        ("codes", codes_pass),
        ("datetime", (dot_time @ datetime_pass).optimize()),
        ("amounts", (ranges @ amounts_pass).optimize()),
        ("numbers", numbers_pass),
        (
            "text",
            (
                tl_rule
                @ abbr_rule
                @ acronyms
                @ leftover
                @ symbols
                @ casing
                @ collapse
                @ tidy
            ).optimize(),
        ),
    ]


def build_acronyms_and_casing(sigma):
    upper = u(UPPER)
    vowel = u("AEIİOÖUÜ")
    cons = u([c for c in UPPER if c not in "AEIİOÖUÜ"])
    token = pynini.closure(upper, 2, 12)
    roman = pynini.closure(u("IVX"), 1)
    domain = pynini.difference(
        token, roman | pynini.union("TL", "USD", "EUR", "GBP")
    ).optimize()

    final = (
        pynini.union(
            *[
                "RT",
                "RK",
                "NT",
                "ST",
                "LT",
                "NK",
                "ŞT",
                "RS",
                "LK",
                "RP",
                "LP",
                "NÇ",
                "RÇ",
                "RZ",
                "RD",
                "RB",
                "NS",
                "KS",
                "PS",
                "NG",
                "RM",
                "LM",
                "RN",
                "LL",
                "SS",
                "KT",
            ]
        )
        | cons
    )
    pron = (
        pynini.closure(cons, 0, 2)
        + pynini.closure(vowel, 1, 2)
        + (pynini.closure(cons, 1, 3) + pynini.closure(vowel, 1, 2)).star
        + final.ques
    ).optimize()
    pron_long = pynini.intersect(pron, pynini.closure(upper, 3, 12)).optimize()
    foreign_i = pynini.union("PIN", "BIST", "WIFI", "FIFA", "IKEA", "VISA")
    as_word_list = pynini.union("TÜSİAD") | foreign_i
    # Pronounceable letter strings that Turkish speakers still spell.
    spelled = pynini.union(
        "IBAN",
        "TEB",
        "CEO",
        "CFO",
        "CTO",
        "COO",
        "CPU",
        "GPU",
        "ERP",
        "DNA",
        "MBA",
        "DSİ",
        "HDI",
        "SOS",
        "API",
        "FAQ",
        "ING",
        "VIP",
        "HIV",
    )
    # I is dotless ı when every vowel is a back vowel, or when the word has a letter only a
    # Turkish keyboard types (GÜNAYDIN): then the writer would have typed İ for i.
    back_only = pynini.closure(pynini.union(cons, u("AIOU"))).optimize()
    turkish_keyboard = (
        pynini.closure(upper) + u("ÇĞÖŞÜİ") + pynini.closure(upper)
    ).optimize()
    dotless = (back_only | turkish_keyboard).optimize()
    # Otherwise an all-caps I in a word is a foreign i (PIN, WIFI).
    lower_map = (
        sm([(c, "i" if c in "Iİ" else c.lower()) for c in UPPER]).closure().optimize()
    )
    spell_one = sm([(c, LETTER_NAMES[c]) for c in UPPER])
    spell = (spell_one + (pynutil.insert(" ") + spell_one).star).optimize()
    lower_tr = (
        sm([(c, "ı" if c == "I" else "i" if c == "İ" else c.lower()) for c in UPPER])
        .closure()
        .optimize()
    )
    word_like = pynini.difference(
        pynini.intersect(domain, pron_long | as_word_list), spelled
    ).optimize()
    as_word = pynutil.add_weight(
        pynini.difference(pynini.intersect(word_like, dotless), foreign_i) @ lower_tr
        | pynini.union(pynini.difference(word_like, dotless), foreign_i) @ lower_map,
        -2,
    )
    reading = (as_word | domain @ spell).optimize()
    graph = reading + (pynini.accep("'") + u(LOWER).plus).ques

    lower_any = u(LOWER + "0123456789")
    punct = u('.,;:!?()"«»-–—/+&')
    left = pynini.union("[BOS]", lower_any + " ", punct + " ", punct, "( ").optimize()
    right = pynini.union(
        "[EOS]",
        " " + lower_any,
        " " + u("0123456789"),
        " " + upper + u(LOWER),
        punct,
        " " + punct,
    ).optimize()
    acronyms = pynini.cdrewrite(graph, left, right, sigma).optimize()

    # Dotless I, except in Roman numerals left over (I/V/X next to I/V/X only).
    other = u([c for c in UPPER + LOWER if c not in "IVX"])
    casing = (
        pynini.cdrewrite(pynini.cross("İ", "i"), "", "", sigma)
        @ pynini.cdrewrite(pynini.cross("I", "ı"), "", other, sigma)
        @ pynini.cdrewrite(pynini.cross("I", "ı"), other | "ı", "", sigma)
    ).optimize()
    return acronyms, casing


def build_boundaries():
    alnum = pynini.union(
        *"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    ).optimize()
    # Whole separator characters only, never a byte inside a Turkish letter.
    ascii_char = pynini.union(*(pynini.escape(chr(c)) for c in range(1, 128)))
    unicode_separator = pynini.union(
        *(
            pynini.escape(chr(c))
            # Latin-1 and General Punctuation cover the separators in Turkish text
            # (NBSP, « », quotes, dashes, ellipsis); the full Unicode range makes
            # every rewrite pass take about 35 s to build.
            for c in [*range(128, 256), *range(0x2000, 0x2070), 0x20BA, 0x20AC]
            if unicodedata.category(chr(c))[0] in "PSZ"
        )
    )
    return (pynini.difference(ascii_char, alnum) | unicode_separator).optimize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=pathlib.Path("turkish-tn"),
        help="Directory for the rule FSTs",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    paths = []
    for i, (name, fst) in enumerate(build_normalizer(), 1):
        path = args.output_dir / f"tr_tn_{i}_{name}.fst"
        fst.write(str(path))
        paths.append(path.as_posix())
        print(f"Wrote {path} ({fst.num_states()} states)", flush=True)
    print("--tts-rule-fsts=" + ",".join(paths))


if __name__ == "__main__":
    main()
