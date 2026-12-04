#!/usr/bin/env python3
# Copyright (c) 2026 Tran Hoai Phu. Apache-2.0.
"""Build vietnamese_tn.fst for sherpa-onnx --tts-rule-fsts.

Pure-Pynini Vietnamese text normalization transducer for offline TTS
(cardinals, decimals, dates, times, currency, measures/percentages,
ordinals, Roman numerals in context, and common symbols).

Install dependency:
  pip install pynini -f https://csukuangfj.github.io/pynini/download.html --no-index

Usage:
  python3 build.py --output vietnamese_tn.fst
"""

import argparse
import pathlib
import sys
import unicodedata

import pynini
from pynini.lib import byte, pynutil

DIGITS = {
    "0": "không",
    "1": "một",
    "2": "hai",
    "3": "ba",
    "4": "bốn",
    "5": "năm",
    "6": "sáu",
    "7": "bảy",
    "8": "tám",
    "9": "chín",
}


def build_cardinal():
    """Vietnamese integer transducer for 0 .. 999,999,999,999 (with optional '.')."""
    d_zero = pynini.cross("0", "không")
    d_1_9 = pynini.string_map([(k, v) for k, v in DIGITS.items() if k != "0"])
    d_2_9 = pynini.string_map(
        [(k, v) for k, v in DIGITS.items() if k not in ("0", "1")]
    )
    d_0_9 = pynini.string_map(list(DIGITS.items()))

    # 10..19: 15 -> "mười lăm", 11 -> "mười một"
    ones_after_ten = pynini.string_map(
        [
            ("1", " một"),
            ("2", " hai"),
            ("3", " ba"),
            ("4", " bốn"),
            ("5", " lăm"),
            ("6", " sáu"),
            ("7", " bảy"),
            ("8", " tám"),
            ("9", " chín"),
        ]
    )
    teens = pynini.cross("1", "mười") + (pynutil.delete("0") | ones_after_ten)

    # 20..99: x1 -> "x mươi mốt", x5 -> "x mươi lăm"
    ones_after_ty = pynini.string_map(
        [
            ("1", " mốt"),
            ("2", " hai"),
            ("3", " ba"),
            ("4", " bốn"),
            ("5", " lăm"),
            ("6", " sáu"),
            ("7", " bảy"),
            ("8", " tám"),
            ("9", " chín"),
        ]
    )
    tens = d_2_9 + pynutil.insert(" mươi") + (pynutil.delete("0") | ones_after_ty)
    two_digit = (teens | tens).optimize()

    # 1..999 (leading group, no leading zeros)
    hundreds_full = (
        d_1_9
        + pynutil.insert(" trăm")
        + (
            pynutil.delete("00")
            | (pynutil.delete("0") + pynutil.insert(" linh ") + d_1_9)
            | (pynutil.insert(" ") + two_digit)
        )
    )
    group_lead = (d_1_9 | two_digit | hundreds_full).optimize()

    # 001..999 (non-leading 3-digit group after nghìn/triệu/tỷ)
    group_mid_nonzero = (
        (pynutil.delete("00") + pynutil.insert("không trăm linh ") + d_1_9)
        | (pynutil.delete("0") + pynutil.insert("không trăm ") + two_digit)
        | hundreds_full
    ).optimize()
    zero_3 = pynutil.delete("000")
    opt_dot = pynutil.delete(".").ques

    def tail(scale_name, inner_tail):
        non_empty = (
            pynutil.insert(" ")
            + group_mid_nonzero
            + pynutil.insert(f" {scale_name}")
            + opt_dot
            + inner_tail
        )
        empty = zero_3 + opt_dot + inner_tail
        return (non_empty | empty).optimize()

    # Base 3-digit final tail (after nghìn)
    tail_units = ((pynutil.insert(" ") + group_mid_nonzero) | zero_3).optimize()
    tail_thousand = tail("nghìn", tail_units)
    tail_million = tail("triệu", tail_thousand)

    # 1..999
    g_units = group_lead
    # 1,000..999,999
    g_thousand = group_lead + pynutil.insert(" nghìn") + opt_dot + tail_units
    # 1,000,000..999,999,999
    g_million = group_lead + pynutil.insert(" triệu") + opt_dot + tail_thousand
    # 1,000,000,000..999,999,999,999
    g_billion = group_lead + pynutil.insert(" tỷ") + opt_dot + tail_million

    non_neg = (d_zero | g_units | g_thousand | g_million | g_billion).optimize()
    negative = pynini.cross("-", "âm ") + (g_units | g_thousand | g_million | g_billion)
    cardinal = (non_neg | negative).optimize()
    return cardinal, non_neg, d_0_9, d_1_9, two_digit


def build_decimal(cardinal, d_0_9):
    """Vietnamese decimals with comma separator: 36,5 -> ba mươi sáu phẩy năm."""
    # Up to 2 digits after comma read as normal number (36,5 -> phẩy năm,
    # 0,25 -> phẩy hai mươi lăm) or digit-by-digit for 3+ / leading-zero digits.
    frac_digits = d_0_9 + (pynutil.insert(" ") + d_0_9).closure(0, 5)
    return (cardinal + pynini.cross(",", " phẩy ") + frac_digits).optimize()


def build_date(non_neg, d_1_9, two_digit):
    """Vietnamese dates (DD/MM/YYYY, DD-MM-YYYY, DD.MM.YYYY, ngày/tháng/năm)."""
    # Days 1..31 (with optional leading zero 01..09)
    day_1_9 = pynutil.delete("0").ques + d_1_9
    day_10_29 = pynini.string_map(
        [("1", "mười"), ("2", "hai mươi")]
    ) + pynini.string_map(
        [
            ("0", ""),
            ("1", " một"),
            ("2", " hai"),
            ("3", " ba"),
            ("4", " bốn"),
            ("5", " lăm"),
            ("6", " sáu"),
            ("7", " bảy"),
            ("8", " tám"),
            ("9", " chín"),
        ]
    )
    # Fix 21 -> hai mươi mốt
    day_21 = pynini.cross("21", "hai mươi mốt")
    day_30_31 = pynini.string_map([("30", "ba mươi"), ("31", "ba mươi mốt")])
    day = (day_1_9 | pynutil.add_weight(day_21, -1) | day_10_29 | day_30_31).optimize()

    # Months 1..12 (with optional leading zero 01..09; 4 -> tư)
    month_map = [
        ("1", "một"),
        ("01", "một"),
        ("2", "hai"),
        ("02", "hai"),
        ("3", "ba"),
        ("03", "ba"),
        ("4", "tư"),
        ("04", "tư"),
        ("5", "năm"),
        ("05", "năm"),
        ("6", "sáu"),
        ("06", "sáu"),
        ("7", "bảy"),
        ("07", "bảy"),
        ("8", "tám"),
        ("08", "tám"),
        ("9", "chín"),
        ("09", "chín"),
        ("10", "mười"),
        ("11", "mười một"),
        ("12", "mười hai"),
    ]
    month = pynini.string_map(month_map).optimize()

    # 4-digit year (1000..2999) so semver like 2.0.3 never matches DD.MM.YYYY
    year_4 = (
        (pynini.union("1", "2") + byte.DIGIT + byte.DIGIT + byte.DIGIT) @ non_neg
    ).optimize()
    year_1_4 = (byte.DIGIT.closure(1, 4) @ non_neg).optimize()

    sep = pynini.union("/", "-", ".")
    day_kw = pynini.union("ngày ", "Ngày ")
    month_kw = pynini.union("tháng ", "Tháng ")
    year_kw = pynini.union("năm ", "Năm ")

    # DD/MM/YYYY, DD-MM-YYYY, DD.MM.YYYY (with optional "ngày "/"Ngày ")
    dmy = (
        pynutil.delete(day_kw).ques
        + pynutil.insert("ngày ")
        + day
        + pynutil.delete(sep)
        + pynutil.insert(" tháng ")
        + month
        + pynutil.delete(sep)
        + pynutil.insert(" năm ")
        + year_4
    )
    # ngày DD/MM or ngày DD-MM (e.g. Ngày 14/4)
    dm = (
        pynutil.delete(day_kw)
        + pynutil.insert("ngày ")
        + day
        + pynutil.delete(pynini.union("/", "-"))
        + pynutil.insert(" tháng ")
        + month
    )
    # tháng MM/YYYY or tháng MM YYYY
    my = (
        pynutil.delete(month_kw)
        + pynutil.insert("tháng ")
        + month
        + pynutil.delete(pynini.union("/", "-", " "))
        + pynutil.insert(" năm ")
        + year_4
    )
    # ngày DD tháng MM năm YYYY / ngày DD tháng MM
    full_kw = (
        pynutil.delete(day_kw)
        + pynutil.insert("ngày ")
        + day
        + pynini.cross(" tháng ", " tháng ")
        + month
        + (pynini.cross(" năm ", " năm ") + year_1_4).ques
    )
    # tháng MM (standing alone, e.g. tháng 4 -> tháng tư)
    m_only = pynutil.delete(month_kw) + pynutil.insert("tháng ") + month
    # năm YYYY (with optional SCN / TCN era suffix)
    era = pynini.string_map(
        [
            (" SCN", " sau công nguyên"),
            (" TCN", " trước công nguyên"),
        ]
    )
    y_only = pynutil.delete(year_kw) + pynutil.insert("năm ") + year_1_4 + era.ques
    return pynini.union(
        pynutil.add_weight(dmy, -15),
        pynutil.add_weight(full_kw, -15),
        pynutil.add_weight(dm, -8),
        pynutil.add_weight(my, -8),
        pynutil.add_weight(m_only, -4),
        pynutil.add_weight(y_only, -4),
    ).optimize()


def build_time(non_neg):
    """Vietnamese clock times: 14h30, 14h, 8:15, 07:05, 9g30."""
    hour_vals = [str(h) for h in range(24)] + [f"0{h}" for h in range(10)]
    hour_map = []
    for h_str in hour_vals:
        spoken = pynini.shortestpath(pynini.escape(str(int(h_str))) @ non_neg).string()
        hour_map.append((h_str, spoken))
    hour = pynini.string_map(hour_map).optimize()

    min_map = []
    for m in range(60):
        spoken = pynini.shortestpath(pynini.escape(str(m)) @ non_neg).string()
        min_map.append((f"{m:02d}", spoken))
        if m < 10:
            min_map.append((str(m), spoken))
    minute = pynini.string_map(min_map).optimize()

    h_only = pynini.union("h", "H")
    h_sep = pynini.union("h", "H", "g", "G")
    # Bare g/G without minutes is gram (5g -> năm gam), not clock time.
    t_h_min = (
        hour
        + pynutil.delete(h_sep)
        + pynutil.insert(" giờ ")
        + minute
        + pynutil.insert(" phút")
    )
    t_h_zero = (
        hour
        + pynutil.delete(
            pynini.union(h_only + pynini.union("00", ""), pynini.union("g", "G") + "00")
        )
        + pynutil.insert(" giờ")
    )
    # 14:30 / 07:05 / 09:00
    t_colon_min = (
        hour
        + pynutil.delete(":")
        + pynutil.insert(" giờ ")
        + minute
        + pynutil.insert(" phút")
    )
    t_colon_zero = hour + pynutil.delete(":00") + pynutil.insert(" giờ")

    return pynini.union(
        pynutil.add_weight(t_h_zero, -1),
        t_h_min,
        pynutil.add_weight(t_colon_zero, -1),
        t_colon_min,
    ).optimize()


def build_money(cardinal, decimal):
    """Vietnamese & common currencies: 15.000đ, 500.000 VNĐ, $100, €50."""
    amount = (pynutil.add_weight(decimal, -1) | cardinal).optimize()
    opt_sp = pynutil.delete(" ").ques

    scale = pynini.string_map(
        [
            (" nghìn", " nghìn"),
            (" ngàn", " ngàn"),
            (" triệu", " triệu"),
            (" tỷ", " tỷ"),
            (" tỉ", " tỉ"),
        ]
    ).ques

    vnd_suffix = pynini.union("đ", "Đ", "VNĐ", "VND", "vnđ", "vnd", "đồng")
    vnd = amount + scale + opt_sp + pynutil.delete(vnd_suffix) + pynutil.insert(" đồng")
    usd_prefix = pynutil.delete("$") + amount + scale + pynutil.insert(" đô la")
    usd_suffix = (
        amount
        + scale
        + opt_sp
        + pynutil.delete(pynini.union("USD", "usd"))
        + pynutil.insert(" đô la")
    )
    eur_prefix = pynutil.delete("€") + amount + scale + pynutil.insert(" ơ rô")
    eur_suffix = (
        amount
        + scale
        + opt_sp
        + pynutil.delete(pynini.union("EUR", "eur"))
        + pynutil.insert(" ơ rô")
    )
    return pynini.union(vnd, usd_prefix, usd_suffix, eur_prefix, eur_suffix).optimize()


def build_measure(cardinal, decimal):
    """Percentages, temperatures, and common SI/everyday units in Vietnamese."""
    amount = (pynutil.add_weight(decimal, -1) | cardinal).optimize()
    opt_sp = pynutil.delete(" ").ques

    units = [
        ("%", "phần trăm"),
        ("°C", "độ xê"),
        ("°F", "độ ép"),
        ("°", "độ"),
        ("km/h", "ki lô mét trên giờ"),
        ("m/s", "mét trên giây"),
        ("km²", "ki lô mét vuông"),
        ("km2", "ki lô mét vuông"),
        ("m²", "mét vuông"),
        ("m2", "mét vuông"),
        ("m³", "mét khối"),
        ("m3", "mét khối"),
        ("cm²", "xăng ti mét vuông"),
        ("km", "ki lô mét"),
        ("cm", "xăng ti mét"),
        ("mm", "mi li mét"),
        ("dm", "đề xi mét"),
        ("kg", "ki lô gam"),
        ("mg", "mi li gam"),
        ("ml", "mi li lít"),
        ("m", "mét"),
        ("g", "gam"),
        ("l", "lít"),
        ("L", "lít"),
        ("kW", "ki lô oát"),
        ("MW", "mê ga oát"),
        ("kWh", "ki lô oát giờ"),
        ("Hz", "héc"),
        ("kHz", "ki lô héc"),
        ("MHz", "mê ga héc"),
        ("GHz", "ghi ga héc"),
        ("GB", "ghi ga bai"),
        ("MB", "mê ga bai"),
        ("KB", "ki lô bai"),
        ("TB", "tê ra bai"),
    ]
    unit_map = pynini.string_map(units).optimize()
    return (amount + opt_sp + pynutil.insert(" ") + unit_map).optimize()


def build_ordinal(non_neg):
    """Vietnamese ordinals: thứ 1 -> thứ nhất, thứ 4 -> thứ tư, Thứ 2 -> thứ hai."""
    kw = pynini.union("thứ ", "Thứ ")
    special = pynini.string_map([("1", "nhất"), ("4", "tư")])
    general = non_neg
    return (
        pynutil.delete(kw)
        + pynutil.insert("thứ ")
        + (pynutil.add_weight(special, -1) | general)
    ).optimize()


def build_roman(non_neg):
    """Contextual Roman numerals I..XXX after thế kỷ / chương / phần / tập / quận."""
    roman_pairs = []
    vals = [
        (10, "X"),
        (9, "IX"),
        (5, "V"),
        (4, "IV"),
        (1, "I"),
    ]
    for n in range(1, 31):
        rem, sym = n, []
        for v, s in vals:
            while rem >= v:
                sym.append(s)
                rem -= v
        spoken = pynini.shortestpath(pynini.escape(str(n)) @ non_neg).string()
        roman_pairs.append(("".join(sym), spoken))
    roman_num = pynini.string_map(roman_pairs).optimize()

    prefixes = [
        ("thế kỷ ", "thế kỷ "),
        ("Thế kỷ ", "thế kỷ "),
        ("thế kỉ ", "thế kỉ "),
        ("Thế kỉ ", "thế kỉ "),
        ("chương ", "chương "),
        ("Chương ", "chương "),
        ("phần ", "phần "),
        ("Phần ", "phần "),
        ("tập ", "tập "),
        ("Tập ", "tập "),
        ("quận ", "quận "),
        ("Quận ", "quận "),
    ]
    return (pynini.string_map(prefixes) + roman_num).optimize()


def build_boundaries():
    alnum = pynini.union(
        *"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    ).optimize()
    # Match complete separator characters, never an interior/final UTF-8 byte
    # of a Vietnamese letter (categories L* and M* are excluded).
    ascii_char = pynini.union(*(pynini.escape(chr(c)) for c in range(1, 128)))
    unicode_separator = pynini.union(
        *(
            pynini.escape(chr(c))
            for c in range(128, sys.maxunicode + 1)
            if unicodedata.category(chr(c))[0] in "PSZ"
        )
    )
    return (pynini.difference(ascii_char, alnum) | unicode_separator).optimize()


def build_normalizer():
    sigma = byte.BYTE.star
    cardinal, non_neg, d_0_9, d_1_9, two_digit = build_cardinal()
    decimal = build_decimal(cardinal, d_0_9)
    date = build_date(non_neg, d_1_9, two_digit)
    clock = build_time(non_neg)
    money = build_money(cardinal, decimal)
    measure = build_measure(cardinal, decimal)
    ordinal = build_ordinal(non_neg)
    roman = build_roman(non_neg)

    # Single unified weighted transducer for one fast cdrewrite pass.
    # Date weights (-4 / -8 / -15) are applied inside build_date so 3-part
    # dates (DD-MM-YYYY) strictly beat 2-part date + bare cardinal (-8 + -1).
    graph = pynini.union(
        date,
        pynutil.add_weight(clock, -7),
        pynutil.add_weight(money, -6),
        pynutil.add_weight(measure, -5),
        pynutil.add_weight(ordinal, -4),
        pynutil.add_weight(roman, -4),
        pynutil.add_weight(decimal, -3),
        pynutil.add_weight(cardinal, -1),
    ).optimize()

    boundary = build_boundaries()
    # Exclude "." and "," from left boundary so dotted versions (v3.14, 2.0.3)
    # are not rewritten mid-token.
    left = pynini.union(
        pynini.difference(boundary, pynini.union(".", ",", "/")), "[BOS]"
    ).optimize()
    # Right boundary allows "." or "," only when NOT followed by a digit
    # (so sentence-ending periods "năm 2026." match, while "2.0.3" stays intact).
    right = pynini.union(
        pynini.difference(boundary, pynini.union(".", ",", "/", ":")),
        "[EOS]",
        "." + pynini.difference(byte.BYTE, byte.DIGIT),
        "." + pynini.accep("[EOS]"),
        "," + pynini.difference(byte.BYTE, byte.DIGIT),
        "," + pynini.accep("[EOS]"),
        "/" + pynini.difference(byte.BYTE, byte.DIGIT),
        "/" + pynini.accep("[EOS]"),
        ":" + pynini.difference(byte.BYTE, byte.DIGIT),
        ":" + pynini.accep("[EOS]"),
    ).optimize()

    main_pass = pynini.cdrewrite(graph, left, right, sigma).optimize()

    # Second lightweight pass for standalone math / punctuation symbols.
    sym_names = {
        "+": "cộng",
        "=": "bằng",
        "&": "và",
        "@": "a còng",
        "%": "phần trăm",
        "×": "nhân",
        "°C": "độ xê",
        "°F": "độ ép",
        "°": "độ",
    }
    sym_rule = pynini.cdrewrite(
        pynini.string_map([(pynini.escape(k), f" {v} ") for k, v in sym_names.items()]),
        "",
        "",
        sigma,
    ).optimize()

    whitespace = pynini.union(" ", "\t", "\r", "\n")
    plain = pynini.difference(byte.BYTE, whitespace)
    space = pynini.cross(whitespace.plus, " ")
    collapse = (
        pynutil.delete(whitespace.star)
        + plain.star
        + (space + plain.plus).star
        + pynutil.delete(whitespace.star)
    ).optimize()

    return (main_pass @ sym_rule @ collapse).optimize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=pathlib.Path("vietnamese_tn.fst"),
        help="Output FST path",
    )
    args = parser.parse_args()

    fst = build_normalizer()
    fst.write(str(args.output))
    print(f"Wrote {args.output} ({fst.num_states()} states)")


if __name__ == "__main__":
    main()
