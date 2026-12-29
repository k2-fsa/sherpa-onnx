#!/usr/bin/env python3
#
# Copyright (c)  2026  zengyw
#
"""Generate the export and publish matrices for export-tiny-asr.yaml."""

import json

if __name__ == "__main__":
    languages = {
        "zapformer": ["ko", "ja", "lt", "lv", "kk", "ky", "th", "lo"],
        "zipformer": ["zh-hans", "zh-hant", "fr", "de", "en", "es", "it", "pt"],
    }
    models = [
        {"arch": arch, "language": lang}
        for arch, langs in languages.items()
        for lang in langs
    ]
    matrix = {
        "export": {"include": models},
        "publish": {
            "include": [
                {**model, "suffix": suffix}
                for model in models
                for suffix in ("", "-int8")
            ]
        },
    }
    print(json.dumps(matrix))
