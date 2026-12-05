#!/usr/bin/env python3
"""Export the official GigaAM-v4 RNN-T 640 ms FP32 stream for Sherpa #4329."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import gigaam
import numpy as np
import onnx
import torch

MODEL = "v4_rnnt"
UPSTREAM = "e9bbf2e773eedd217c6f0d3b89b9728c41332b7d"
CHECKPOINT_FILES = {
    "v4_rnnt.ckpt": "3b44d3f09af3619e5a36efa86debc2807158e077457d41f683b9155ca7bd5f19",
    "v4_rnnt_e2e_tokenizer.model": "f547bcb38e071694ef1ddb25d9d40c86b4ab88cd0b16ab9fd52f27dd52c48e39",
    "v4_rnnt_raw_tokenizer.model": "dcbe2598d1b374065091832970593a06065d498a43fbb1787de73e180d0556bc",
}
NOTICE = """GigaAM-v4 RNN-T streaming, exported to ONNX for sherpa-onnx.

Original model and checkpoint: Copyright (c) 2026 Giga, MIT. See LICENSE.
https://github.com/salute-developers/GigaAM

The upstream GigaAM encoder credits code adapted from Xiaomi Corp.,
Daniel Povey, and Zengwei Yao under Apache License 2.0.
https://github.com/salute-developers/GigaAM/blob/{upstream}/gigaam/encoder.py
See LICENSE-APACHE-2.0.
""".format(upstream=UPSTREAM)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_tokens(model, output):
    for name in ("e2e", "raw"):
        tokenizer = model.decodings[name].tokenizer.model
        blank = model.heads[name].decoder.blank_id
        if tokenizer.vocab_size() != 1024 or blank != 1024:
            raise ValueError(f"{name}: Sherpa expects 1024 pieces followed by blank ID 1024")
        with (output / f"tokens.{name}.txt").open("w", encoding="utf-8") as file:
            for index in range(blank):
                file.write(f"{tokenizer.id_to_piece(index)} {index}\n")
            file.write(f"<blk> {blank}\n")


def export(model, staging, output):
    model.to_onnx(
        str(staging),
        dtype=torch.float32,
        streaming=True,
        future_context_ms=640,
        dynamic_context=False,
    )
    manifest = json.loads((staging / "streaming.json").read_text(encoding="utf-8"))
    prefix = manifest["model_name"]
    files = [manifest["frontend"]["file"], manifest["step"]["file"], f"{prefix}.yaml"]
    for name in ("e2e", "raw"):
        files.extend(
            f"{prefix}_{name}_{suffix}"
            for suffix in ("decoder.onnx", "joint.onnx", "tokenizer.model")
        )
    for name in files:
        (staging / name).rename(output / name)
        if name.endswith(".onnx"):
            onnx.checker.check_model(str(output / name))

    # The upstream API also exports an offline helper and an advance graph.
    # Neither is used by the stateful Sherpa recognizer.
    manifest.pop("whole", None)
    manifest.pop("advance", None)
    body = json.dumps(manifest, indent=2) + "\n"
    for name in ("streaming.json", f"{prefix}.streaming.json"):
        (output / name).write_text(body, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir", type=Path, required=True, help="Local v4 checkpoint cache with licenses"
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="New directory for the FP32 streaming package"
    )
    args = parser.parse_args()
    source, output = args.source_dir.resolve(), args.output_dir.resolve()
    if output.exists():
        parser.error("--output-dir must be a new directory")
    for name, digest in CHECKPOINT_FILES.items():
        path = source / name
        if not path.is_file() or sha256(path) != digest:
            parser.error(f"Missing file or SHA-256 mismatch: {path}")
    for name in ("LICENSE", "LICENSE-APACHE-2.0"):
        if not (source / name).is_file():
            parser.error(f"Missing license: {source / name}")

    torch.set_num_threads(3)
    model = gigaam.load_model(
        MODEL, device="cpu", fp16_encoder=False, download_root=str(source)
    ).float().eval()

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp)
        package = staging / "package"
        package.mkdir()
        write_tokens(model, package)
        mel = model.preprocessor.featurizer[0]
        np.savez(
            package / "mel.npz",
            window=mel.spectrogram.window.numpy(),
            filterbank=mel.mel_scale.fb.numpy(),
        )
        export(model, staging, package)
        for name in ("LICENSE", "LICENSE-APACHE-2.0"):
            shutil.copyfile(source / name, package / name)
        (package / "NOTICE").write_text(NOTICE, encoding="utf-8")
        checksums = [f"{sha256(path)}  {path.name}\n" for path in sorted(package.iterdir())]
        (package / "SHA256SUMS").write_text("".join(checksums), encoding="ascii")
        package.rename(output)
    print(f"Saved FP32 streaming graphs to {output}")


if __name__ == "__main__":
    main()
