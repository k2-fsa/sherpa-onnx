#!/usr/bin/env python3
# Copyright (c)  2026  Xiaomi Corporation
#
# Prepare Libra-TTS ONNX graphs for sherpa-onnx: attach sherpa-onnx metadata to
# the upstream ONNX files (talker.onnx, predictor.onnx, decoder.onnx) and copy
# the configuration, tokenizer and front-end tables next to them.

import argparse
import json
import shutil
from pathlib import Path

import onnx

FILES = [
    "config.json",
    "tokenizer.json",
    "frontend/en_acronyms.txt",
    "frontend/en_lexicon.tsv",
    "frontend/zh_rare_tokens.json",
]
ONNX_FILES = ["talker.onnx", "predictor.onnx", "decoder.onnx"]


def get_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-id",
        type=str,
        default="Ekam/Libra-TTS",
        help="Hugging Face repo to download when --src-dir is not given",
    )
    parser.add_argument(
        "--src-dir",
        type=Path,
        default=None,
        help="Local directory containing upstream Libra-TTS onnx/ and config files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for the prepared sherpa-onnx model files",
    )
    return parser.parse_args()


def add_meta_data(model, meta_data: dict):
    while len(model.metadata_props):
        model.metadata_props.pop()
    for key, value in meta_data.items():
        meta = model.metadata_props.add()
        meta.key = key
        meta.value = str(value)


def main():
    args = get_args()
    src = args.src_dir
    if src is None:
        from huggingface_hub import snapshot_download

        src = Path(
            snapshot_download(
                args.repo_id,
                allow_patterns=["onnx/*.onnx"] + FILES,
            )
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.load(open(src / "config.json", encoding="utf-8"))

    for rel in FILES:
        dst = args.output_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / rel, dst)

    speaker_names = [v["name"] for v in cfg["voices"]]
    meta_data = {
        "model_type": "libra-tts",
        "language": ",".join(sorted(cfg["languages"])),
        "sample_rate": cfg["sample_rate"],
        "frame_rate": cfg["frame_rate"],
        "num_code_groups": cfg["num_code_groups"],
        "codebook_size": cfg["codebook_size"],
        "eos": cfg["codec_ids"]["eos"],
        "suppressed_code0": ",".join(str(x) for x in cfg["suppressed_code0"]),
        "default_voice": cfg["default_voice"],
        "speaker_names": ",".join(speaker_names),
        "speaker2id": ",".join(f"{v['name']}->{v['id']}" for v in cfg["voices"]),
        "id2speaker": ",".join(f"{v['id']}->{v['name']}" for v in cfg["voices"]),
        "n_speakers": len(speaker_names),
        "version": 1,
        "model_url": f"https://huggingface.co/{args.repo_id}",
        "see_also": "https://github.com/ekambrar100/Libra-TTS",
        "maintainer": "k2-fsa",
        "comment": (
            "Libra-TTS 0.3B (Qwen3-TTS-12Hz fine-tune/distill, Apache-2.0). "
            "Three graphs: talker.onnx, predictor.onnx, decoder.onnx. "
            "Keep config.json, tokenizer.json and frontend/ in the same folder."
        ),
    }

    for name in ONNX_FILES:
        src_file = src / "onnx" / name
        out_file = args.output_dir / name
        model = onnx.load(str(src_file))
        add_meta_data(model, meta_data)
        onnx.save(model, str(out_file))
        onnx.checker.check_model(str(out_file))
        print(f"Saved and checked {out_file} ({out_file.stat().st_size} bytes)")

    print("Metadata:", meta_data)


if __name__ == "__main__":
    main()
