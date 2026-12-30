#!/usr/bin/env python3
# Copyright (c)  2026  Darshith-845

"""
Export the CTC branch of a non-streaming NeMo FastConformer model (hybrid
transducer + CTC, or CTC only) to a fixed-length portable LiteRT (.tflite)
model.

Usage:

    ./export-tflite-ctc-non-streaming.py --model parakeet-tdt_ctc-110m --lengths 5,10

--model is a model name for nemo_asr.models.ASRModel.from_pretrained() or a
local .nemo file.

Each length (in seconds) is exported as one signature. A signature takes:

  - input_features: float32 (1, T, 80), where T = round(seconds * 100). These
    are the same 80-dim fbank features, one row per 10 ms, that
    test-onnx-ctc-non-streaming.py computes, normalized per feature over the
    valid rows when the model's normalize_type is per_feature. Rows after
    input_lengths must be zero.
  - input_lengths: int32 (1,), the valid rows (<= T)

and returns:

  - log_probs: float32 (1, F, vocab_size + 1), log-softmax normalized; the
    blank is the last token
  - log_probs_lengths: int32 (1,), the valid output frames

Unlike the ONNX export, the input is (1, T, 80), not (1, 80, T), so that
padding is appended rows.

Padding is masked inside the graph, so a shorter utterance zero-padded to T
gives the same log_probs on its valid frames as an unpadded run.

This needs a NeMo version whose ConvSubsampling masks padding between its
convolutions (MaskedConvSequential); it was tested with nemo_toolkit 3.0.0.
"""

import argparse
import math
import types
from pathlib import Path

import litert_torch
import nemo.collections.asr as nemo_asr
import torch
from nemo.collections.asr.modules import ConvASRDecoder
from nemo.collections.asr.parts.submodules.subsampling import MaskedConvSequential


def get_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="A NeMo model name, e.g. parakeet-tdt_ctc-110m, or a .nemo file",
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


def masked_conv_forward(self, x: torch.Tensor, lengths: torch.Tensor):
    """Replaces MaskedConvSequential.forward() for the export.

    It computes the same thing, but its mask is (N, 1, T, 1) and broadcast,
    because the LiteRT converter rejects the multiply with the mask that
    NeMo expands to (N, C, T, F).
    """
    x = x.unsqueeze(1)  # (N, 1, T, F)
    lengths = lengths.to(torch.int64)

    def mask(t: torch.Tensor) -> torch.Tensor:
        valid = torch.arange(t.shape[2], device=t.device)[None, :] < lengths[:, None]
        return valid[:, None, :, None].to(t.dtype)

    for layer in self:
        x = x * mask(x)
        x = layer(x)
        if hasattr(layer, "stride") and layer.stride != (1, 1):
            if hasattr(layer, "_left_padding"):
                padding = (layer._left_padding, layer._right_padding)
            else:
                padding = layer.padding
            lengths = (
                lengths + padding[0] + padding[1] - layer.kernel_size[0]
            ) // layer.stride[0] + 1
    x = x * mask(x)
    return x, lengths


class CtcWrapper(torch.nn.Module):
    """The encoder and the CTC decoder, with named outputs and int32 lengths."""

    def __init__(self, encoder: torch.nn.Module, decoder: ConvASRDecoder):
        super().__init__()
        conv = getattr(encoder.pre_encode, "conv", None)
        if not isinstance(conv, MaskedConvSequential):
            raise ValueError(
                "The subsampling of this encoder does not mask padding. "
                "Use a newer nemo_toolkit (tested with 3.0.0)."
            )
        conv.forward = types.MethodType(masked_conv_forward, conv)
        # With a chunking factor above 1, a batch of one goes through
        # conv_split_by_channel(), which skips the masked forward above.
        # 1 means no chunking for inputs this small.
        encoder.pre_encode.subsampling_conv_chunking_factor = 1
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, input_features: torch.Tensor, input_lengths: torch.Tensor):
        """
        Args:
          input_features: (1, T, 80), float32
          input_lengths: (1,), int32
        Returns:
          A dict with log_probs (1, F, vocab_size + 1) float32 and
          log_probs_lengths (1,) int32.
        """
        x = input_features.transpose(1, 2)  # (1, 80, T)
        encoder_out, encoder_out_lengths = self.encoder(
            audio_signal=x, length=input_lengths.to(torch.int64)
        )
        # ConvASRDecoder returns log_softmax() of its output.
        log_probs = self.decoder(encoder_output=encoder_out)
        return {
            "log_probs": log_probs,
            "log_probs_lengths": encoder_out_lengths.to(torch.int32),
        }


def get_ctc_decoder(asr_model) -> ConvASRDecoder:
    # A hybrid model keeps its CTC decoder in ctc_decoder; its decoder is the
    # transducer's prediction network.
    decoder = getattr(asr_model, "ctc_decoder", None)
    if decoder is None:
        decoder = asr_model.decoder
    if not isinstance(decoder, ConvASRDecoder):
        raise ValueError(f"Expected a CTC decoder, given {type(decoder)}")
    return decoder


def lengths_to_frames(lengths: str):
    lengths_sec = [float(s) for s in lengths.split(",") if s.strip()]
    if not lengths_sec or any(not math.isfinite(s) or s <= 0 for s in lengths_sec):
        raise ValueError("--lengths must name positive finite lengths in seconds")
    # One input row per 10 ms
    return sorted({max(9, int(round(sec * 100))) for sec in lengths_sec})


def convert(wrapper: CtcWrapper, frames_list, output: str):
    def make_sample(frames: int):
        return {
            "input_features": torch.randn(1, frames, 80, dtype=torch.float32),
            "input_lengths": torch.tensor([frames], dtype=torch.int32),
        }

    first = frames_list[0]
    edge_model = litert_torch.signature(
        f"t{first}", wrapper, sample_kwargs=make_sample(first)
    )
    for frames in frames_list[1:]:
        edge_model = edge_model.signature(
            f"t{frames}", wrapper, sample_kwargs=make_sample(frames)
        )
    edge_model = edge_model.convert()

    out = Path(output)
    edge_model.export(str(out))
    print(f"saved to {out} (input rows: {frames_list})")


@torch.no_grad()
def main():
    args = get_args()
    frames_list = lengths_to_frames(args.lengths)

    if args.model.endswith(".nemo"):
        asr_model = nemo_asr.models.ASRModel.restore_from(
            args.model, map_location=torch.device("cpu")
        )
    else:
        asr_model = nemo_asr.models.ASRModel.from_pretrained(
            model_name=args.model, map_location=torch.device("cpu")
        )
    asr_model.eval()

    decoder = get_ctc_decoder(asr_model)
    vocabulary = list(decoder.vocabulary)
    assert len(vocabulary) + 1 == decoder.num_classes_with_blank, (
        len(vocabulary),
        decoder.num_classes_with_blank,
    )

    with open("./tokens.txt", "w", encoding="utf-8") as f:
        for i, s in enumerate(vocabulary):
            f.write(f"{s} {i}\n")
        f.write(f"<blk> {len(vocabulary)}\n")
        print("Saved to tokens.txt")

    normalize_type = asr_model.cfg.preprocessor.normalize
    if normalize_type == "NA":
        normalize_type = ""
    # The .tflite file has no metadata; print what the ONNX export saves in it.
    print(
        {
            "vocab_size": len(vocabulary),
            "normalize_type": normalize_type,
            "subsampling_factor": getattr(asr_model.encoder, "subsampling_factor", 8),
        }
    )

    wrapper = CtcWrapper(asr_model.encoder.eval(), decoder.eval()).eval()
    convert(wrapper, frames_list, args.output)


if __name__ == "__main__":
    main()
