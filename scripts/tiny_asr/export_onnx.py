#!/usr/bin/env python3
"""Export a fixed-language, full-context TinyASR Zapformer (TZF7)."""

import argparse
import json
from pathlib import Path

import onnx
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from safetensors.torch import load_file
from torch import nn

from decoder import Decoder
from joiner import Joiner
from zap_subsampling import Conv2dSubsampling
from zapformer import RelPosScores, Zapformer


class RelativePositionBasis(nn.Module):
    """Uncached triangular frequency basis for full-context ONNX inference."""

    def __init__(self, freqs):
        super().__init__()
        self.register_buffer("freqs", freqs)

    def forward(self, seq_len, left_context_len, device):
        # The recipe caches 2*T-1 rows at trace time. Build them for the
        # actual length instead. ORT's CPU Sin/Cos kernels require float32.
        t = torch.arange(1 - seq_len, seq_len, device=device).float()[:, None]
        widths = self.freqs[1:] - self.freqs[:-1]
        left = torch.cat((widths[:1], widths))
        right = torch.cat((widths, widths[-1:]))
        a, b = t * left, t * right

        # Factor out exp(i*freq*t) in compute_angular_freq_basis_triangular.
        # The half-angle form avoids subtracting nearly equal cosines.
        def sinc(x):
            return torch.where(x == 0, 1.0, x.sin() / x)

        real = (left * sinc(a / 2).square() + right * sinc(b / 2).square()) / (
            left + right
        )
        # Near zero, expand the sinc difference through the cubic term.
        imag = torch.where(
            torch.maximum(a.abs(), b.abs()) < 0.15,
            (a - b) / 3 * (1 - (a.square() + b.square()) / 20),
            2 * (sinc(b) - sinc(a)) / (a + b),
        )
        phase = t * self.freqs
        cos, sin = phase.cos(), phase.sin()
        return torch.cat((cos * real - sin * imag, sin * real + cos * imag), dim=1)


class Encoder(nn.Module):
    def __init__(self, cfg, lang):
        super().__init__()

        def dims(name):
            return tuple(cfg[f"{name}.{i}"] for i in range(cfg["n_stacks"]))

        dim = cfg["encoder_dim.0"]
        self.encoder_embed = Conv2dSubsampling(80, dim)
        self.encoder = Zapformer(
            input_dim=dim,
            downsampling_factor=dims("downsampling_factor"),
            encoder_dim=dims("encoder_dim"),
            num_encoder_layers=dims("num_encoder_layers"),
            query_head_dim=dims("query_head_dim"),
            value_head_dim=dims("value_head_dim"),
            pos_head_dim=dims("pos_head_dim"),
            num_heads=dims("num_heads"),
            feedforward_multiple=(4, 4, 3, 4),  # v10 c6 training recipe
            conv_params=dims("cnn_module_kernel"),
            causal=True,
            chunk_size=(-1,),
        )
        self.register_buffer("lang", lang, persistent=False)

    def forward(self, x, x_lens):
        # TinyASR's encode_audio returns no tokens below 16 feature frames.
        # Pad only when the entire batch is short so the convolutions can run.
        short = x_lens < 16
        pad = (16 - x_lens.max()).clamp_min(0)
        x = nn.functional.pad(x, (0, 0, 0, pad))
        x, x_lens = self.encoder_embed(x, x_lens.clamp_min(16))
        mask = torch.arange(x.size(1)) >= x_lens.unsqueeze(1)
        x, x_lens = self.encoder(
            (x + self.lang).transpose(0, 1), x_lens, mask, aux_loss_scale=0.0
        )
        return x.transpose(0, 1), x_lens.masked_fill(short, 0)


class PredictionNet(nn.Module):
    def __init__(self, cfg, vocab_size, lang):
        super().__init__()
        self.decoder = Decoder(
            vocab_size,
            512,
            blank_id=0,
            context_size=cfg["context"],
            dec_conv2_k=cfg["dec_conv2_k"],
        )
        self.register_buffer("lang", lang, persistent=False)

    def forward(self, y):
        return self.decoder(y, need_pad=False).squeeze(1) + self.lang


def language_mask(cfg, text, lang, tokens):
    # Match tinyasr's shared vocabulary, language blocks and script exclusions.
    shared, size = cfg["shared"], cfg["lang_size"]
    allowed = set(range(shared))
    if cfg["first_block_all"]:
        allowed.update(range(shared, shared + size))
    start = shared + lang * size
    allowed.update(range(start, start + size))
    scripts = [set(text.get(f"lang.{i}.own", "")) for i in range(cfg["n_langs"])]
    excluded = set.union(*scripts) - scripts[lang]
    return torch.tensor(
        [i not in allowed or not excluded.isdisjoint(t) for i, t in enumerate(tokens)]
    )


class JointNet(nn.Module):
    def __init__(self, mask):
        super().__init__()
        self.joiner = Joiner(512, 512, 512, len(mask), num_durations=5)
        self.register_buffer("mask", mask if mask.any() else None, persistent=False)

    def forward(self, encoder_out, decoder_out):
        logits, durations = self.joiner.forward_tdt(encoder_out, decoder_out)
        if self.mask is not None:
            logits = logits.masked_fill(self.mask, -1e4)
        # Keep token logits first, then TDT durations 0, 1, 2, 3, 4.
        return torch.cat((logits, durations), dim=-1)


def load_model(checkpoint, language):
    root = checkpoint.parent
    config = json.loads((root / "config.json").read_text())
    if config["format"] != "TZF7":
        raise ValueError("Expected a TinyASR Zapformer TZF7 checkpoint")
    cfg, text = config["runtime_config"], config["text_config"]
    langs = [text[f"lang.{i}"] for i in range(cfg["n_langs"])]
    lang = langs.index(language)
    tokens = json.loads((root / "tokens.json").read_text())
    state = load_file(checkpoint)
    encoder = Encoder(cfg, state["lang_embed.weight"][lang])
    decoder = PredictionNet(cfg, len(tokens), state["lang_dec.weight"][lang])
    joiner = JointNet(language_mask(cfg, text, lang, tokens))
    # Omit the auxiliary training heads, but load each inference module strictly.
    for module in (encoder, decoder, joiner):
        module.load_state_dict({k: state[k] for k in module.state_dict()})
        module.eval()
    return encoder, decoder, joiner, tokens


def export(module, inputs, filename, names, outputs, metadata):
    axes = {name: {0: "N"} for name in names + outputs}
    if filename == "encoder.onnx":
        axes["x"][1] = "T"
        axes["encoder_out"][1] = "T_out"
    torch.onnx.export(
        module,
        inputs,
        filename,
        input_names=names,
        output_names=outputs,
        dynamic_axes=axes,
        opset_version=17,
        dynamo=False,
    )
    model = onnx.load(filename)
    onnx.helper.set_model_props(model, {k: str(v) for k, v in metadata.items()})
    onnx.checker.check_model(model)
    onnx.save(model, filename)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--language", required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    encoder, decoder, joiner, tokens = load_model(args.checkpoint, args.language)
    context = decoder.decoder.context_size
    # Keep the original double-precision recipe as the test reference.
    for module in encoder.modules():
        if isinstance(module, RelPosScores):
            module.angular_freq_basis = RelativePositionBasis(
                module.angular_freq_basis.freqs
            )
    export(
        encoder,
        (torch.zeros(1, 203, 80), torch.tensor([203])),
        "encoder.onnx",
        ["x", "x_lens"],
        ["encoder_out", "encoder_out_lens"],
        {
            "model_type": "tiny_asr",
            "version": 1,
            "language": args.language,
            "author": "TelegramMessenger",
            "maintainer": "k2-fsa",
            "url": "https://huggingface.co/TelegramMessenger/TinyASR",
            "license": "GPL-3.0",
        },
    )
    export(
        decoder,
        (torch.zeros(1, context, dtype=torch.int64),),
        "decoder.onnx",
        ["y"],
        ["decoder_out"],
        {"context_size": context, "vocab_size": len(tokens)},
    )
    export(
        joiner,
        (torch.zeros(1, 512), torch.zeros(1, 512)),
        "joiner.onnx",
        ["encoder_out", "decoder_out"],
        ["logits"],
        {"num_durations": joiner.joiner.duration_linear.out_features},
    )
    # Quantize linear layers and the decoder embedding. Keep convolutions in
    # FP32 so the models do not require ConvInteger kernels.
    for name in ("encoder", "decoder", "joiner"):
        output = f"{name}.int8.onnx"
        quantize_dynamic(
            f"{name}.onnx",
            output,
            op_types_to_quantize=(
                ["MatMul", "Gather"] if name == "decoder" else ["MatMul"]
            ),
            per_channel=True,
            weight_type=QuantType.QUInt8 if name == "encoder" else QuantType.QInt8,
        )
        onnx.checker.check_model(output)

    with open("tokens.txt", "w", encoding="utf-8") as f:
        for idx, token in enumerate(tokens):
            print(token, idx, file=f)


if __name__ == "__main__":
    main()
