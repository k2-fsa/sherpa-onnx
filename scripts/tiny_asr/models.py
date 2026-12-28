#!/usr/bin/env python3
#
# Copyright (c)  2026  zengyw
#
"""List export targets from TinyASR's pinned checkpoints/float32/*/config.json."""

import argparse
import json
from pathlib import Path

# Preserve the order and spelling of lang.i in each checkpoint.
LANGUAGES = {
    "am": "am",
    "ar": "ar ar-EG ar-Levantine ar-Gulf ar-IQ ar-MA ar-DZ ar-TN ar-LY ar-SD ar-YE ar-MR",
    "be": "be",
    "bg-sr-hr-bs-sl-mk": "bg sr sr_latn hr bs sl mk",
    "bn": "bn",
    "el": "el",
    "en-es-it-pt": "en es it pt",
    "en-fa": "en fa",
    "en-km": "en km",
    "en-ru-uk": "en ru uk",
    "fa": "fa",
    "fr-de": "fr de",
    "gu-bn-pa-si-or-as": "gu bn pa si or as",
    "he": "he",
    "hi-mr-ur": "hi hi-Deva mr mr-Deva ur",
    "hu-fi-et": "hu fi et",
    "id-ms": "id ms",
    "ja": "ja ja-Hira ja-Kana",
    "ka-hy": "ka hy",
    "kk-ky": "kk ky",
    "ko": "ko",
    "ku": "ku-Kurmanji ku-Sorani",
    "lt-lv": "lt lv",
    "mn": "mn",
    "my": "my",
    "nl-sv-no-da-is-af": "nl sv no-Bokmål no-Nynorsk da is af",
    "pl-cs-sk": "pl cs sk",
    "ro-sq": "ro sq",
    "ta-te-kn-ml": "ta te kn ml",
    "tg": "tg",
    "th-lo": "th lo",
    "tk": "tk",
    "tr-az": "tr az",
    "tt-ba": "tt ba",
    "uz": "en uz-Latn uz-Latin-Russian uz-Cyrl",
    "vi": "vi",
    "yue": "yue",
    "zh": "zh-Hans zh-Hant",
}

# Prefer the standalone fa and bn checkpoints and the en-ru-uk English model.
DEFAULTS = {"en": "en-ru-uk", "bn": "bn", "fa": "fa"}


def models(manifest):
    for row in json.loads(manifest.read_text()):
        if not row["model"].endswith(".tzf.gz"):
            continue
        pack = row["model"][:-7]
        for lang in LANGUAGES[pack].split():
            key = lang.lower().replace("å", "a").replace("_", "-")
            if DEFAULTS.get(lang, pack) != pack:
                key += f"-from-{pack}"
            yield key, lang, row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", help="all or one model ID, e.g. ko, zh-hans, en")
    parser.add_argument("--matrix", action="store_true")
    args = parser.parse_args()
    target = args.target.lower()
    matrix = []
    for key, lang, row in models(Path("manifest.json")):
        if key != target and not (args.matrix and target == "all"):
            continue
        arch = row["architecture"]
        name = f"sherpa-onnx-tiny-asr-{arch}-{key}"
        if not args.matrix:
            print(
                name, arch, lang, row["checkpoint"], row["weight_origin"], row["sha256"]
            )

            return
        matrix.append({"id": key, "name": name})

    if not matrix:
        parser.error(f"Unknown TinyASR target: {args.target}")
    print(json.dumps(matrix))


if __name__ == "__main__":
    main()
