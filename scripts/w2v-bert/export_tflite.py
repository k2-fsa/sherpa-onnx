#!/usr/bin/env python3
# Copyright (c)  2026  graehl

"""
Export a w2v-BERT 2.0 CTC model (transformers' Wav2Vec2BertForCTC) to a
fixed-length portable LiteRT (.tflite) model.

Usage:

    ./export_tflite.py --model-id proxectonos/w2v-bert-2.0-gl --lengths 5,10

Each length (in seconds) is exported as one signature (or one file per length
with --separate-files). A signature takes:

  - input_features: float32 (1, P, 160), where P = round(seconds / 0.02)
  - input_lengths: int32 (1,), the valid rows (<= P)

and returns:

  - log_probs: float32 (1, F, vocab_size), log-softmax normalized
  - log_probs_lengths: int32 (1,), the valid output frames

Padding is masked inside the graph, so a shorter utterance zero-padded to P
gives the same log_probs as an unpadded run.

To compile a portable .tflite for a Google Tensor TPU (Pixel 10 Tensor_G5 or
Pixel 11 Tensor_G6), use Google's gated Tensor SDK (ai_edge_litert.aot):

    from ai_edge_litert.aot import aot_compile
    from ai_edge_litert.aot.vendors.google_tensor import target as gt_target
    aot_compile.aot_compile(
        "model.tflite",
        target=gt_target.Target(gt_target.SocModel.TENSOR_G6),
        output_dir="./compiled",
    )
"""

import argparse
from pathlib import Path

import litert_torch
import torch
from transformers import AutoModelForCTC, AutoProcessor

from export_onnx import Wrapper, generate_tokens


def get_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="proxectonos/w2v-bert-2.0-gl",
        help="A Wav2Vec2BertForCTC checkpoint on Hugging Face, or a local "
        "directory holding one",
    )
    parser.add_argument(
        "--lengths",
        type=str,
        default="10",
        help="Comma-separated fixed input lengths in seconds (e.g. 5,10)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="model.tflite",
        help="Output .tflite filename",
    )
    return parser.parse_args()


class LiteRtWrapper(torch.nn.Module):
    """Wrapper returning a dict of named outputs with int32 lengths for LiteRT."""

    def __init__(self, wrapped: Wrapper):
        super().__init__()
        self.wrapped = wrapped

    def forward(self, input_features: torch.Tensor, input_lengths: torch.Tensor):
        log_probs, log_probs_lengths = self.wrapped(
            input_features, input_lengths.to(torch.int64)
        )
        return {
            "log_probs": log_probs,
            "log_probs_lengths": log_probs_lengths.to(torch.int32),
        }


@torch.no_grad()
def main():
    args = get_args()
    lengths_sec = [float(s) for s in args.lengths.split(",") if s.strip()]
    if not lengths_sec:
        raise ValueError("--lengths must name at least one positive length")

    processor = AutoProcessor.from_pretrained(args.model_id)
    model = AutoModelForCTC.from_pretrained(args.model_id, dtype=torch.float32)
    model.eval()

    generate_tokens(
        processor.tokenizer, model.config.vocab_size, model.config.pad_token_id
    )

    wrapped = LiteRtWrapper(Wrapper(model).eval()).eval()

    def make_sample(sec: float):
        positions = max(2, int(round(sec / 0.02)))
        return {
            "input_features": torch.randn(1, positions, 160, dtype=torch.float32),
            "input_lengths": torch.tensor([positions], dtype=torch.int32),
        }

    first_sec = lengths_sec[0]
    edge_model = litert_torch.signature(
        f"s{int(round(first_sec))}",
        wrapped,
        sample_kwargs=make_sample(first_sec),
    )
    for sec in lengths_sec[1:]:
        edge_model = edge_model.signature(
            f"s{int(round(sec))}",
            wrapped,
            sample_kwargs=make_sample(sec),
        )
    edge_model = edge_model.convert()

    out = Path(args.output)
    edge_model.export(str(out))
    print(f"saved to {out} (lengths: {lengths_sec} s)")


if __name__ == "__main__":
    main()
