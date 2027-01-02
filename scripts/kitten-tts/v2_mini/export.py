#!/usr/bin/env python3

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def export(source: Path, output: Path, weights: str) -> None:
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    if config["type"] != "KITTEN2_TINY" or config["family"] != "mini":
        raise ValueError("Expected a Kitten TTS 2 Mini model directory")

    model_files = {
        language["model_files"][weights] for language in config["languages"].values()
    }
    if len(model_files) != 1:
        raise ValueError("Expected one ONNX graph shared by all Mini languages")
    (model_file,) = model_files

    vocab = json.loads((source / config["vocab"]).read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source / model_file, output / "model.onnx")
    with (output / "tokens.txt").open("w", encoding="utf-8", newline="\n") as f:
        for token, token_id in sorted(vocab.items(), key=lambda item: item[1]):
            f.write(f"{token} {token_id}\n")

    languages = {}
    for code, language in config["languages"].items():
        speakers = [voice["key"] for voice in config["voices"][code]]
        voice_file = f"voices-{code}.bin"
        with np.load(source / language["voices"], allow_pickle=False) as voices:
            with (output / voice_file).open("wb") as f:
                for speaker in speakers:
                    style = voices[speaker]
                    if style.shape != (510, 256):
                        raise ValueError(
                            f"{code}/{speaker}: unexpected shape {style.shape}"
                        )
                    f.write(style.astype("<f4", copy=False).tobytes())
        languages[code] = {"file": voice_file, "speakers": speakers}

    manifest = {
        "model_type": "kitten-tts-2-mini",
        "weights": weights,
        "sample_rate": config["sample_rate"],
        "default_language": config["default_language"],
        "start_id": 0,
        "end_id": 10,
        "pad_id": 0,
        "style_shape": [510, 256],
        "languages": languages,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Package Kitten TTS 2 Mini ONNX assets"
    )
    parser.add_argument("source", type=Path, help="Local Kitten TTS 2 Mini snapshot")
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument("--weights", choices=("int8", "int4"), default="int8")
    args = parser.parse_args()
    export(args.source, args.output, args.weights)


if __name__ == "__main__":
    main()
