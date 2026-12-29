#!/usr/bin/env python3
#
# Copyright (c)  2026  zengyw
#
"""Save the first test recording from a Google FLEURS archive."""

import io
import subprocess
import sys
import tarfile
from pathlib import Path

import soundfile as sf


def main():
    locale, filename = sys.argv[1:]
    url = (
        "https://huggingface.co/datasets/google/fleurs/resolve/"
        f"70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/{locale}/audio/test.tar.gz"
    )
    # The first WAV in each pinned archive fits in 1.5 MiB.
    size = 1536 * 1024
    data = subprocess.check_output(
        [
            "curl",
            "-fsSL",
            "--retry",
            "3",
            "--range",
            f"0-{size - 1}",
            "--max-filesize",
            str(size),
            url,
        ]
    )
    with tarfile.open(fileobj=io.BytesIO(data), mode="r|gz") as archive:
        entry = next(f for f in archive if f.isfile() and f.name.endswith(".wav"))
        audio, rate = sf.read(
            io.BytesIO(archive.extractfile(entry).read()), dtype="float32"
        )

    sf.write(filename, audio, rate, subtype="PCM_16")
    print(
        f"Test audio converted to 16-bit PCM from [{Path(entry.name).name}]({url}), "
        "Google FLEURS ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/))."
    )


if __name__ == "__main__":
    main()
