#!/usr/bin/env python3
# Copyright (c)  2026  Xiaomi Corporation

import argparse
import time
from pathlib import Path

import soundfile as sf

from libra_tts_onnx import LibraTts


def get_args():
    parser = argparse.ArgumentParser(
        description="Run Libra-TTS with the onnxruntime Python API"
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        required=True,
        help="Folder produced by export_onnx.py",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("."),
        help="Directory to write synthesized wav files to",
    )
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--provider", type=str, default="cpu", choices=["cpu", "cuda"])
    return parser.parse_args()


def main():
    args = get_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tts = LibraTts(args.model_dir, num_threads=args.num_threads, provider=args.provider)
    print(
        f"providers: {tts.providers}, sample_rate: {tts.sample_rate}, voices: {tts.voices}"
    )

    cases = [
        ("Some days, the smallest moments are the ones we remember.", "en", "nina"),
        ("The National Institutes of Health study the immune system.", "en", "omar"),
        ("今天天气很好，我们去公园散步吧。", "zh", "aliya"),
        ("Hola, ¿qué tal? Hoy es un buen día para caminar.", "es", "jon"),
    ]

    for i, (text, lang, voice) in enumerate(cases):
        start = time.time()
        audio = tts.generate(text, voice=voice, lang=lang, seed=0)
        elapsed = time.time() - start
        duration = len(audio.samples) / audio.sample_rate
        rtf = elapsed / duration if duration > 0 else 0.0
        out = args.output_dir / f"libra-tts-{i}-{voice}.wav"
        sf.write(
            str(out), audio.samples, samplerate=audio.sample_rate, subtype="PCM_16"
        )
        print(f"[{voice}/{lang}] {text}")
        print(f"  Saved to {out}")
        print(
            f"  Elapsed seconds: {elapsed:.3f}, audio duration: {duration:.3f}s, RTF: {rtf:.3f}"
        )


if __name__ == "__main__":
    main()
