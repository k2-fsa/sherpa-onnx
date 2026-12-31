#!/usr/bin/env python3
#
# Copyright (c)  2026  Xiaomi Corporation

"""Forced alignment with Ciada and the sherpa-onnx Python API.

Ciada is one model for all languages. The phones in the lexicon are IPA. This
file uses the lexicon and the test wav of the english-mfa-v3.1.0 model package
and writes a Praat TextGrid. The paths are hard-coded below.

How to get the model, the lexicon and the test wav:

  wget https://github.com/moglearn/ciada/releases/download/v0.3.1/ciada-v0.3.1.tar.bz2
  tar xvf ciada-v0.3.1.tar.bz2

  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/fa-models/english-mfa-v3.1.0.tar.bz2
  tar xf english-mfa-v3.1.0.tar.bz2

How to run:

  python3 ./python-api-examples/forced-alignment-ciada.py

Output:

  ciada.TextGrid in the current directory. Open it with Praat
  (https://www.fon.hum.uva.nl/praat/) to visualize the phone and word
  boundaries.

See also scripts/ciada/README.md, and forced-alignment-english.py for the MFA
models.
"""

import sys
import time

import sherpa_onnx
import soundfile as sf


def main():
    # Print UTF-8 regardless of the console encoding (Windows
    # defaults to a legacy codepage and cannot print hanzi).
    sys.stdout.reconfigure(encoding="utf-8")

    model_dir = "./ciada-v0.3.1"
    lexicon = "./english-mfa-v3.1.0/lexicon.txt"
    wav = "./english-mfa-v3.1.0/en.wav"
    text = (
        "ask not what your country can do for you, "
        "ask what you can do for your country."
    )

    audio, sample_rate = sf.read(wav, dtype="float32", always_2d=True)
    audio = audio[:, 0]  # only use the first channel

    # audio is a 1-D float32 numpy array normalized to the range [-1, 1]
    # sample_rate does not need to be 16000 Hz

    config = sherpa_onnx.ForcedAlignerConfig()
    config.model_type = "ciada"
    config.model_dir = model_dir
    config.lexicon = lexicon
    config.num_threads = 1

    begin_init = time.perf_counter()
    aligner = sherpa_onnx.ForcedAligner(config)
    s = aligner.create_stream()
    end_init = time.perf_counter()

    s.accept_waveform(sample_rate, audio)

    begin = time.perf_counter()
    result = aligner.compute(s, text)
    end = time.perf_counter()

    # tiers[0] is always the "phones" tier, tiers[1] the "words" tier
    phones = result.tiers[0]
    words = result.tiers[1]

    print(f"--- {phones.name} ({len(phones.intervals)} intervals) ---")
    for interval in phones.intervals:
        print(f"{interval.start:.2f} - {interval.end:.2f}  {interval.text}")

    print(f"--- {words.name} ({len(words.intervals)} intervals) ---")
    for interval in words.intervals:
        print(f"{interval.start:.2f} - {interval.end:.2f}  {interval.text}")

    with open("ciada.TextGrid", "w", encoding="utf-8") as f:
        f.write(result.textgrid)
    print("wrote ciada.TextGrid")

    # time statistics, like sherpa-onnx-fa prints
    init_seconds = end_init - begin_init
    elapsed_seconds = end - begin
    audio_duration = len(audio) / sample_rate
    num_phones = len(result.tiers[0].intervals) if result.tiers else 0
    num_words = len(result.tiers[1].intervals) if len(result.tiers) > 1 else 0
    print(f"init is done in {init_seconds:.3f} s")
    print(f"Elapsed seconds: {elapsed_seconds:.3f} s")
    print(
        f"Real time factor (RTF): {elapsed_seconds:.3f} / {audio_duration:.3f}"
        f" = {elapsed_seconds / audio_duration:.3f}"
    )
    print(f"phones: {num_phones}, words: {num_words}")


if __name__ == "__main__":
    main()
