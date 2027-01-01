#!/usr/bin/env python3
# Copyright (c) 2026 Hedy AI
"""Run with ``pip install kaldifst`` and ``python3 example.py english_tn.fst``.

Use the same file with sherpa-onnx's ``--tts-rule-fsts=english_tn.fst``.
"""

import argparse

import kaldifst


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fst", help="Path to english_tn.fst")
    args = parser.parse_args()

    normalizer = kaldifst.TextNormalizer(args.fst)
    for text, expected in [
        ("There are 42 items.", "There are forty two items."),
        ("The price is $12.50.", "The price is twelve dollars fifty cents."),
        ("The increase was 0.5%.", "The increase was zero point five percent."),
        ("We meet at 12:00 PM.", "We meet at twelve p m."),
        (
            "In 1969, people watched the moon landing.",
            "In nineteen sixty nine, people watched the moon landing.",
        ),
        (
            "The 1990s, 2010s and '80s, not 1000s or 30s.",
            "The nineteen nineties, twenty tens and eighties, not 1000s or 30s.",
        ),
        ("This is the 21st item.", "This is the twenty first item."),
        (
            "The city has 1,250,000 residents.",
            "The city has one million two hundred fifty thousand residents.",
        ),
        (
            "It costs $1,250.50, not $20,000.",
            "It costs one thousand two hundred and fifty dollars fifty cents, "
            "not twenty thousand dollars.",
        ),
        (
            "It raised $1.5 million, not $2 million.",
            "It raised one point five million dollars, not two million dollars.",
        ),
        ("It is a $3 million dollar home.", "It is a three million dollar home."),
        ("2 + 2 = 4.", "two plus two equals four."),
        ("I am calm.", "I am calm."),
    ]:
        result = normalizer.normalize(text)
        print(f"{text} → {result}")
        assert (
            result == expected
        ), f"For {text!r}, expected {expected!r}, got {result!r}"


if __name__ == "__main__":
    main()
