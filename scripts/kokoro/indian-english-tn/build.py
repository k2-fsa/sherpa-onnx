#!/usr/bin/env python3
"""Build indian_english_tn.fst for sherpa-onnx --tts-rule-fsts.

It rewrites rupees and Indian digit grouping into text that english_tn.fst can
read, e.g., "₹1,50,000" -> "1 lakh 50,000 rupees", so pass it first:

  --tts-rule-fsts=indian_english_tn.fst,english_tn.fst

lexicon-en-us.txt has no "lakh", "crore" or "paise", and unknown words are
skipped, so pass the lexicon.txt in this directory as well, e.g.,

  --kokoro-lexicon=lexicon-en-us.txt,lexicon.txt

Install dependency:
  pip install pynini -f https://csukuangfj.github.io/pynini/download.html --no-index

Usage:
  python3 build.py --output indian_english_tn.fst
"""

import argparse
from pathlib import Path

import pynini
from pynini.lib import byte, pynutil

DIGIT = byte.DIGIT
NONZERO = pynini.union(*"123456789")
delete = pynutil.delete
insert = pynutil.insert
cost = pynutil.add_weight

# Nonzero groups of 2 and 3 digits without their leading zeros, e.g., "05" -> "5"
TWO_DIGITS = (NONZERO + DIGIT) | (delete("0") + NONZERO)
THREE_DIGITS = (NONZERO + DIGIT**2) | (delete("0") + TWO_DIGITS)


def lakh_and_crore(comma):
    """Read at least 1 lakh, where comma is the separator between the groups."""
    sep = delete(comma)
    thousands = TWO_DIGITS + (pynini.accep(",") if comma else insert(","))
    below_lakh = pynini.union(
        insert(" ") + thousands + DIGIT**3,
        delete("00" + comma) + insert(" ") + THREE_DIGITS,
        delete("00" + comma + "000"),
    )
    lakh = NONZERO + DIGIT.ques + insert(" lakh") + sep + below_lakh
    crore = NONZERO + DIGIT.ques + (sep + DIGIT**2).ques + insert(" crore")
    lakh_in_crore = (insert(" ") + TWO_DIGITS + insert(" lakh")) | delete("00")
    return lakh | (crore + sep + lakh_in_crore + sep + below_lakh)


def build_rules():
    sigma = byte.BYTE.star
    grouped = lakh_and_crore(",").optimize()

    # english_tn.fst spells out 5 or more digits that have no comma.
    small = NONZERO + DIGIT ** (0, 3)
    small |= NONZERO + DIGIT.ques + (pynini.accep(",") | insert(",")) + DIGIT**3
    western = NONZERO + DIGIT ** (0, 2) + ("," + DIGIT**3) ** (1, 4)
    whole = pynini.union(small, western, grouped, lakh_and_crore("")).optimize()
    number = whole | ((whole | "0") + "." + DIGIT.plus)

    space = delete(pynini.accep(" ").ques)
    symbol = delete(pynini.union("₹", "Rs.", "Rs", "rs.", "rs", "INR")) + space
    rupees = insert(" rupees")
    one_rupee = pynini.cross("1", "1 rupee")
    whole_rupees = one_rupee | (pynini.difference(DIGIT.plus, "1") @ whole + rupees)
    whole_rupees |= pynini.difference(whole.copy().project("input"), DIGIT.plus) @ (
        whole + rupees
    )

    paise = pynini.cross("01", "1 paisa") | (
        pynini.union(
            pynini.difference(TWO_DIGITS.copy().project("input"), "01") @ TWO_DIGITS,
            NONZERO + insert("0"),
        )
        + insert(" paise")
    )
    amount = pynini.union(
        (whole_rupees | ("0" + rupees)) + delete(pynini.union(".00", ".0").ques),
        whole_rupees + pynini.cross(".", " ") + paise,
        delete("0.") + paise,
        whole + "." + DIGIT ** (3, 6) + rupees,
    )

    words = ("thousand", "lakh", "crore", "million", "billion", "trillion")
    scale = pynini.accep(" ") + pynini.union(
        *words, *(pynini.cross(w + "s", w) for w in ("lakh", "crore"))
    )
    short = {
        "k": "thousand",
        "K": "thousand",
        "L": "lakh",
        "cr": "crore",
        "Cr": "crore",
    }
    scale |= space + pynini.union(*(pynini.cross(k, " " + v) for k, v in short.items()))
    # A lower cost prefers the longest match, e.g., "₹5 lakh" over "₹5".
    lakh_crore = " lakh crore" + delete(pynini.accep("s").ques)
    scaled = (cost(scale, 0.25) | lakh_crore) + rupees

    to = pynini.union(*(pynini.cross(d, " to ") for d in ("-", " - ", "–", " – ")))
    to += symbol.ques
    money = symbol + pynini.union(
        cost(amount, 3),
        cost(amount + delete("/-"), 2),
        cost(number + to + number + rupees, 1),
        number + (to + number).ques + scaled,
    )
    # "₹500 rupees" already has the word
    money += cost("", 0.5) | delete(" rupee" + pynini.accep("s").ques)

    # "1,50,000.50" without a currency
    decimal = pynini.cross(".", " point") + (insert(" ") + DIGIT).plus
    rule = (money | (grouped + decimal.ques)).optimize()

    alnum = byte.ALNUM
    boundary = pynini.difference(byte.BYTE, alnum).optimize()
    point = pynini.union(".", ",")
    left = pynini.difference(boundary, point) | "[BOS]"
    not_digit = pynini.difference(byte.BYTE, DIGIT) | "[EOS]"
    right = pynini.difference(boundary, point) | "[EOS]" | (point + not_digit)
    return pynini.cdrewrite(rule, left, right.optimize(), sigma).optimize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("indian_english_tn.fst"))
    args = parser.parse_args()

    fst = build_rules()
    fst.write(str(args.output))
    print(f"Wrote {args.output} ({fst.num_states()} states)")


if __name__ == "__main__":
    main()
