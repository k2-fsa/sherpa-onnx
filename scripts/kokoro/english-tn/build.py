#!/usr/bin/env python3
# Copyright 2026 Hedy AI. Apache-2.0. Uses NVIDIA NeMo's Apache-2.0 grammars.
"""Build english_tn.fst for sherpa-onnx --tts-rule-fsts.

See the export-kokoro-english-tn workflow for pip installation commands.
Run ``python3 build.py`` to write the FST to the current directory.
"""

import argparse
import pathlib
import sys
import unicodedata

import pynini
from pynini.lib import byte, pynutil
from nemo_text_processing.text_normalization.en.taggers.cardinal import (
    CardinalFst as CT,
)
from nemo_text_processing.text_normalization.en.verbalizers.cardinal import (
    CardinalFst as CV,
)
from nemo_text_processing.text_normalization.en.taggers.decimal import DecimalFst as DT
from nemo_text_processing.text_normalization.en.verbalizers.decimal import (
    DecimalFst as DV,
)
from nemo_text_processing.text_normalization.en.taggers.money import MoneyFst as MT
from nemo_text_processing.text_normalization.en.verbalizers.money import MoneyFst as MV
from nemo_text_processing.text_normalization.en.taggers.time import TimeFst as TT
from nemo_text_processing.text_normalization.en.verbalizers.time import TimeFst as TV
from nemo_text_processing.text_normalization.en.taggers.ordinal import OrdinalFst as OT
from nemo_text_processing.text_normalization.en.verbalizers.ordinal import (
    OrdinalFst as OV,
)
from nemo_text_processing.text_normalization.en.taggers.date import (
    get_four_digit_year_graph,
)


def number_rules(sigma):
    c = CT(deterministic=True)
    cv = CV(deterministic=True)
    d = DT(c, deterministic=True)
    dv = DV(cv, deterministic=True)
    # Compose classification with verbalization before exporting. Raw NeMo FAR
    # taggers alone produce structured tokens that sherpa does not parse.
    card = (c.fst @ cv.fst).optimize()
    decimal = (d.fst @ dv.fst).optimize()
    money = (
        MT(c, d, deterministic=True).fst @ MV(dv, deterministic=True).fst
    ).optimize()
    # NeMo admits equally weighted dollar/us-dollar synonyms for bare "$".
    # Restrict that preference by input so explicit "US$" retains its currency.
    bare_dollar = pynini.accep("$") + sigma
    money = (
        (pynini.difference(sigma, bare_dollar) @ money)
        | (bare_dollar @ money @ pynini.difference(sigma, sigma + "us dollar" + sigma))
    ).optimize()
    # Direct tagger/verbalizer composition misses whole-currency and .00 forms.
    digits = pynini.closure(byte.DIGIT | ",", 1)
    # Short amounts only, up to "$1,500 million": longer ones make the FST much larger.
    whole_amount = byte.DIGIT ** (1, 3) | (byte.DIGIT + "," + byte.DIGIT**3)
    amount = whole_amount | (whole_amount.ques + "." + byte.DIGIT.plus)
    scale = pynini.union(
        *(
            " " + (pynini.accep(word) | pynini.cross(word.capitalize(), word))
            for word in ("thousand", "million", "billion", "trillion")
        )
    )
    whole_money = scaled_money = None
    for sym, singular, plural in [
        ("$", "dollar", "dollars"),
        ("US$", "us dollar", "us dollars"),
        ("£", "pound", "pounds"),
        ("€", "euro", "euros"),
    ]:
        whole = pynini.cross(sym + "1", "one " + singular) | (
            pynutil.delete(sym)
            + (pynini.difference(digits, "1") @ card)
            + pynutil.insert(" " + plural)
        )
        whole_money = whole if whole_money is None else whole_money | whole
        # Move the currency after the scale: "$1.5 million" -> "1.5 million dollars".
        # Keep a currency that is already there: "$1.5 million dollars".
        scaled = (
            pynutil.delete(sym)
            + amount
            + scale
            + (
                pynutil.insert(" " + plural)
                | pynutil.add_weight(pynini.union(" " + singular, " " + plural), -1)
            )
        )
        scaled_money = scaled if scaled_money is None else scaled_money | scaled
    whole_money = whole_money.optimize()
    zero_cents = (
        pynini.union("$", "US$", "£", "€") + digits + pynutil.delete(".00")
    ) @ whole_money
    # Prefer the complete .00 span over a whole-money prefix ending before the dot.
    money = (money | whole_money | pynutil.add_weight(zero_cents, -0.2)).optimize()
    clock = (TT(c, deterministic=True).fst @ TV(deterministic=True).fst).optimize()
    ordinal = (OT(c, deterministic=True).fst @ OV(deterministic=True).fst).optimize()
    percent = (decimal | card) + pynini.cross("%", " percent")
    year = get_four_digit_year_graph(deterministic=True).optimize()
    # "1990s" -> "nineteen nineties", "'90s" -> "nineties". Skip "1000s" and "90s",
    # which can mean "thousands" and "90 seconds". NeMo's years miss "2010s".
    century = pynini.union("1" + pynini.union(*"123456789"), "2" + byte.DIGIT)
    short_decade = pynutil.delete(pynini.union("'", "\u2018", "\u2019")) + (
        (pynini.union(*"23456789") + "0") @ card
    )
    plural = sigma + (pynini.cross("y", "ies") | pynutil.insert("s"))
    plural @= pynini.difference(sigma, sigma + "ys")
    decade = ((century + byte.DIGIT + "0") @ year) | short_decade
    decade = decade @ plural + pynutil.delete("s")
    # Percent spans take precedence over their numeric substrings.
    # Money and time are rewritten first to prevent competing numeric spans.
    # Boundary restriction intentionally leaves version strings such as v3.14
    # unchanged; this is a measured subset, not a full English TN product.
    graph = pynini.union(
        # Positive weights make one match for "1,000" cheaper than two.
        pynutil.add_weight(percent, 0.25),
        pynutil.add_weight(decimal, 0.5),
        pynutil.add_weight(ordinal, 0.5),
        pynutil.add_weight(card, 1),
    ).optimize()
    alnum = pynini.union(
        *"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    ).optimize()
    # Match complete separator characters, never an interior/final UTF-8 byte.
    # Letters, numbers and combining marks are not separators; Unicode
    # punctuation, symbols and spaces still separate numbers from words.
    ascii_char = pynini.union(*(pynini.escape(chr(c)) for c in range(1, 128)))
    unicode_separator = pynini.union(
        *(
            pynini.escape(chr(c))
            for c in range(128, sys.maxunicode + 1)
            if unicodedata.category(chr(c))[0] in "PSZ"
        )
    )
    boundary = (pynini.difference(ascii_char, alnum) | unicode_separator).optimize()
    contextual_year = pynini.cdrewrite(
        year,
        pynini.union(boundary, "[BOS]") + pynini.union("In ", "in ", "year ", "Year "),
        pynini.union(boundary, "[EOS]"),
        sigma,
    ).optimize()
    left_boundary = pynini.difference(boundary, ".").optimize()
    numeric = pynini.cdrewrite(
        graph,
        pynini.union(left_boundary, "[BOS]"),
        pynini.union(boundary, "[EOS]"),
        sigma,
    ).optimize()
    # The other passes read the amount once its currency has moved.
    scaled_monetary_or_decade = pynini.cdrewrite(
        (scaled_money | decade).optimize(),
        pynini.union(left_boundary, "[BOS]"),
        pynini.union(boundary, "[EOS]"),
        sigma,
    ).optimize()
    monetary = pynini.cdrewrite(
        money,
        pynini.union(left_boundary, "[BOS]"),
        pynini.union(boundary, "[EOS]"),
        sigma,
    ).optimize()
    # In a single weighted numeric union, "12:00 PM" can win as cardinal
    # "12" plus time "00 PM". Separate passes keep complete time fields intact.
    # A colon between digits is not a new time boundary; label colons still are.
    time_left = pynini.union(
        pynini.difference(left_boundary, ":"),
        "[BOS]",
        pynini.difference(byte.BYTE, byte.DIGIT) + ":",
        pynini.accep("[BOS]") + ":",
    )
    time_right = pynini.union(
        pynini.difference(boundary, ":"),
        "[EOS]",
        ":" + pynini.difference(byte.BYTE, byte.DIGIT),
        ":" + pynini.accep("[EOS]"),
    )
    # Consume a meridiem before allowing the bare-clock path to add o'clock.
    # NeMo canonicalizes am/pm only in a time; bare prose "I am" is untouched.
    clock_with_suffix = (
        clock @ (sigma + pynini.union(" AM", " PM") + sigma)
    ).optimize()
    timed_suffix = pynini.cdrewrite(
        clock_with_suffix, time_left, time_right, sigma
    ).optimize()
    timed = pynini.cdrewrite(clock, time_left, time_right, sigma).optimize()
    rules = (contextual_year @ monetary @ timed_suffix @ timed @ numeric).optimize()
    # Composing this pass last keeps the build small.
    return (scaled_monetary_or_decade @ rules).optimize()


def symbol_rules(sigma):
    names = {
        "+": "plus",
        "=": "equals",
        "&": "and",
        "@": "at",
        "#": "hash",
        "*": "times",
        "<": "less than",
        ">": "greater than",
        "%": "percent",
        "$": "dollar",
        "/": "slash",
        "\\": "backslash",
        "_": "underscore",
        "|": "bar",
        "^": "caret",
        "~": "tilde",
    }
    boundary = pynini.union(
        *(pynini.escape(c) for c in ' \t\r\n.,!?;:()[]{}"-' + "".join(names))
    )
    meridiem = pynini.cdrewrite(
        pynini.string_map([("AM", "a m"), ("PM", "p m")]),
        boundary | "[BOS]",
        boundary | "[EOS]",
        sigma,
    ).optimize()
    symbols = pynini.string_map(
        [(pynini.escape(c), f" {name} ") for c, name in names.items()]
    )
    symbols = pynini.cdrewrite(symbols, "", "", sigma).optimize()

    whitespace = pynini.union(" ", "\t", "\r", "\n")
    plain = pynini.difference(byte.BYTE, whitespace)
    space = pynini.cross(whitespace.plus, " ")
    collapse = plain.star + (space + plain.plus).star + space.ques
    return (meridiem @ symbols @ collapse.optimize()).optimize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=pathlib.Path, default=pathlib.Path("english_tn.fst")
    )
    args = parser.parse_args()

    sigma = byte.BYTE.star
    fst = (number_rules(sigma) @ symbol_rules(sigma)).optimize()
    fst.write(str(args.output))


if __name__ == "__main__":
    main()
