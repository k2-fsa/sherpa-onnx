#!/usr/bin/env python3
"""Test indian_english_tn.fst followed by english_tn.fst with kaldifst.

Use the same files with sherpa-onnx's
``--tts-rule-fsts=indian_english_tn.fst,english_tn.fst``.
"""

import argparse

import kaldifst


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("indian_english_tn")
    parser.add_argument("english_tn")
    args = parser.parse_args()

    normalizers = [
        kaldifst.TextNormalizer(f) for f in (args.indian_english_tn, args.english_tn)
    ]
    examples = [
        ("It costs ₹500.", "It costs five hundred rupees."),
        ("Rs. 99.50", "ninety nine rupees fifty paise"),
        ("₹1,50,000", "one lakh fifty thousand rupees"),
        ("₹150000/-", "one lakh fifty thousand rupees"),
        (
            "₹1,23,45,678",
            "one crore twenty three lakh forty five thousand "
            "six hundred and seventy eight rupees",
        ),
        ("₹2.5 crore", "two point five crore rupees"),
        ("₹5L or ₹10k", "five lakh rupees or ten thousand rupees"),
        ("₹0", "zero rupees"),
        ("₹500 rupees", "five hundred rupees"),
        ("₹2 lakh rupees", "two lakh rupees"),
        ("₹1 lakh crore", "one lakh crore rupees"),
        ("₹2-3 lakh", "two to three lakh rupees"),
        ("₹500-₹1,000", "five hundred to one thousand rupees"),
        ("1,50,000 people", "one lakh fifty thousand people"),
        (
            "1,047,702 people paid $5.50",
            "one million forty seven thousand seven hundred and two people paid "
            "five dollars fifty cents",
        ),
    ]
    for text, expected in examples:
        actual = text
        for normalizer in normalizers:
            actual = normalizer.normalize(actual)
        print(f"{text} → {actual}")
        if actual != expected:
            raise AssertionError(f"For {text!r}, expected {expected!r}, got {actual!r}")


if __name__ == "__main__":
    main()
