#!/usr/bin/env python3
#
# Copyright (c)  2026  zengyw
#
"""Generate the export and publish matrices for export-tiny-asr.yaml."""

import json

if __name__ == "__main__":
    languages = ["ko", "ja", "lt", "lv", "kk", "ky", "th", "lo"]
    matrix = {
        "export": {"language": languages},
        "publish": {"language": languages, "suffix": ["", "-int8"]},
    }
    print(json.dumps(matrix))
