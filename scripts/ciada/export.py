#!/usr/bin/env python3
# Copyright (c)  2026  Xiaomi Corporation

"""Make a model directory for sherpa-onnx-fa --model-type=ciada

It copies the networks from the Python package ciada and puts everything that
the C++ code needs to know about phones into the metadata of pairs.onnx.

  pip install ciada onnx
  python3 ./export.py --out-dir ./ciada
"""

import argparse
import json
import shutil
import unicodedata
from importlib import resources
from pathlib import Path

import ciada
import onnx
from ciada import sounds


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="./ciada")
    return parser.parse_args()


def get_aliases():
    """Characters that the model writes in another way, e.g., ɚ -> ə˞ and
    the precomposed ã -> a + tilde."""
    ans = dict(sounds.SAME)
    for i in list(range(0xC0, 0x250)) + list(range(0x1E00, 0x1F00)):
        c = chr(i)
        d = unicodedata.normalize("NFD", c)
        # ç is a unit of its own
        if len(d) > 1 and c != "ç":
            ans[c] = "".join(sounds.SAME.get(k, k) for k in d)
    return ans


def get_meta_data():
    data = resources.files("ciada").joinpath("data")
    units = [
        line.split()[0]
        for line in data.joinpath("tokens.txt").read_text("utf-8").splitlines()
    ]
    table = sounds.unit_table()
    assert len(units) == table.shape[0], (len(units), table.shape)

    lengths = json.loads(data.joinpath("lengths.json").read_text("utf-8"))
    phones = {"<unk>": lengths["other"], **lengths["sounds"]}
    # The logarithm of the weight of a length is
    # -0.5 * weight * ((x - mean) / stddev)**2
    scale = lengths["weight"] ** -0.5

    aliases = [k for pair in get_aliases().items() for k in pair]
    lists = {
        "units": units,
        "unit_features": [f"{k:.7g}" for k in table.reshape(-1).tolist()],
        "marks": sounds.MARKS,
        "aliases": aliases,
        "length_phones": phones,
        "length_mean": [f"{mean:.7g}" for mean, _ in phones.values()],
        "length_stddev": [f"{std * scale:.7g}" for _, std in phones.values()],
    }
    assert not any("," in k for v in lists.values() for k in v)

    return {
        "model_type": "ciada",
        "version": "1",
        "model_author": "moglearn",
        "url": "https://github.com/moglearn/ciada",
        "comment": f"ciada {ciada.__version__}",
        **{k: ",".join(v) for k, v in lists.items()},
    }


def main():
    out_dir = Path(get_args().out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    weights = Path(ciada.__file__).parent / "weights"
    for name in ("speech.onnx", "listen.onnx"):
        shutil.copyfile(weights / name, out_dir / name)

    model = onnx.load(str(weights / "pairs.onnx"))
    onnx.helper.set_model_props(model, get_meta_data())
    onnx.save(model, str(out_dir / "pairs.onnx"))
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    main()
