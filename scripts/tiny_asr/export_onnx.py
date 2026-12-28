#!/usr/bin/env python3
"""Export a fixed-language, full-context TinyASR Zapformer or Zipformer."""

import argparse
import inspect
import json
import math
from pathlib import Path

import onnx
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from safetensors.torch import load_file
from torch import nn

from decoder import Decoder
from joiner import Joiner


class Positions(nn.Module):
    """Generate compact relative positions past the recipe's 2000-frame cache."""

    def __init__(self, layer):
        super().__init__()
        self.scale = math.sqrt(layer.embed_dim)
        self.period = layer.length_factor * layer.embed_dim / (2 * math.pi)
        self.register_buffer(
            "freq", torch.arange(1, layer.embed_dim // 2 + 1), persistent=False
        )

    def forward(self, x):
        t = torch.arange(1 - x.size(0), x.size(0)).float()[:, None]
        u = (
            self.scale
            * t.sign()
            * ((t.abs() + self.scale).log() - math.log(self.scale))
        )
        angles = (u / self.period).atan() * self.freq
        p = torch.stack((angles.cos(), angles.sin()), dim=-1).flatten(1)
        return torch.cat((p[:, :-1], torch.ones_like(t)), dim=1).unsqueeze(0)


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
    def __init__(self, cfg, lang, architecture):
        super().__init__()

        def dims(name):
            return tuple(cfg[f"{name}.{i}"] for i in range(cfg["n_stacks"]))

        common = dict(
            downsampling_factor=dims("downsampling_factor"),
            encoder_dim=dims("encoder_dim"),
            num_encoder_layers=dims("num_encoder_layers"),
            query_head_dim=dims("query_head_dim"),
            value_head_dim=dims("value_head_dim"),
            pos_head_dim=dims("pos_head_dim"),
            num_heads=dims("num_heads"),
            causal=True,
            chunk_size=(-1,),
        )
        self.architecture = architecture
        dim = cfg["encoder_dim.0"]
        if architecture == "zapformer":
            from zap_subsampling import Conv2dSubsampling
            from zapformer import Zapformer

            self.encoder = Zapformer(
                input_dim=dim,
                feedforward_multiple=(4, 4, 3, 4),  # v10 c6 training recipe
                conv_params=dims("cnn_module_kernel"),
                **common,
            )
        else:
            from subsampling import Conv2dSubsampling
            from zipformer import Zipformer2

            self.encoder = Zipformer2(
                encoder_unmasked_dim=dims("encoder_dim"),
                feedforward_dim=dims("feedforward_dim"),
                cnn_module_kernel=dims("cnn_module_kernel"),
                pos_dim=cfg["pos_dim"],
                **common,
            )
        self.encoder_embed = Conv2dSubsampling(80, dim)
        self.register_buffer("lang", lang, persistent=False)

    def forward(self, x, x_lens):
        # TinyASR's encode_audio returns no tokens below 16 feature frames.
        # Pad only when the entire batch is short so the convolutions can run.
        short = x_lens < 16
        pad = (16 - x_lens.max()).clamp_min(0)
        x = nn.functional.pad(x, (0, 0, 0, pad))
        x, x_lens = self.encoder_embed(x, x_lens.clamp_min(16))
        mask = torch.arange(x.size(1)) >= x_lens.unsqueeze(1)
        x, x_lens = self.encoder((x + self.lang).transpose(0, 1), x_lens, mask)
        return x.transpose(0, 1), x_lens.masked_fill(short, 0)


class PredictionNet(nn.Module):
    def __init__(self, cfg, vocab_size, lang, hidden_size):
        super().__init__()
        options = {}
        if "dec_conv2_k" in cfg:
            options["dec_conv2_k"] = cfg["dec_conv2_k"]
        self.decoder = Decoder(
            vocab_size,
            512,
            blank_id=0,
            context_size=cfg["context"],
            lstm_hidden=hidden_size,
            **options,
        )
        self.register_buffer("lang", lang, persistent=False)

    def forward(self, y, state=None):
        d = self.decoder
        out = d(y, need_pad=False).squeeze(1)
        if self.lang is not None:
            out = out + self.lang
        if state is None:
            return out

        # Only the newest token advances the LSTM. At startup this is one blank.
        h, c = state.transpose(0, 1).split(1)
        _, (h, c) = d.lstm(d.embedding(y[:, -1:]), (h, c))
        out = out + d.lstm_gate * d.lstm_proj(h[0])
        return out, torch.cat((h, c), dim=0).transpose(0, 1)


def language_mask(cfg, text, lang, tokens):
    # Match tinyasr's shared vocabulary, language blocks and script exclusions.
    shared, size = cfg["shared"], cfg["lang_size"]
    allowed = set(range(shared))
    if cfg.get("first_block_all", 1):
        allowed.update(range(shared, shared + size))
    start = shared + lang * size
    allowed.update(range(start, start + size))
    scripts = [set(text.get(f"lang.{i}.own", "")) for i in range(cfg["n_langs"])]
    excluded = set.union(*scripts) - scripts[lang]
    return torch.tensor(
        [
            t == "<unused>" or i not in allowed or not excluded.isdisjoint(t)
            for i, t in enumerate(tokens)
        ]
    )


class JointNet(nn.Module):
    def __init__(self, mask, num_durations):
        super().__init__()
        self.num_durations = num_durations
        self.joiner = Joiner(512, 512, 512, len(mask), num_durations=num_durations)
        self.register_buffer("mask", mask if mask.any() else None, persistent=False)

    def forward(self, encoder_out, decoder_out):
        if self.num_durations:
            logits, durations = self.joiner.forward_tdt(encoder_out, decoder_out)
        else:
            logits = self.joiner(encoder_out, decoder_out)
        if self.mask is not None:
            logits = logits.masked_fill(self.mask, -1e4)
        if not self.num_durations:
            return logits
        # Keep token logits first, then TDT durations 0, 1, 2, 3, 4.
        return torch.cat((logits, durations), dim=-1)


def load_model(checkpoint, language):
    root = checkpoint.parent
    config = json.loads((root / "config.json").read_text())
    architecture = config["architecture"]
    if architecture not in ("zipformer", "zapformer"):
        raise ValueError(f"Unsupported TinyASR architecture: {architecture}")
    cfg, text = config["runtime_config"], config["text_config"]
    langs = [text[f"lang.{i}"] for i in range(cfg["n_langs"])]
    lang = langs.index(language)
    tokens = json.loads((root / "tokens.json").read_text())
    state = load_file(checkpoint)
    # Training checkpoints omit the trailing placeholder blocks used for
    # script and dialect aliases in the runtime vocabulary.
    rows = state["decoder.embedding.weight"].shape[0]
    if rows < len(tokens):
        if set(tokens[rows:]) != {"<unused>"}:
            raise ValueError("Missing active TinyASR vocabulary rows")
        tokens = tokens[:rows]
    if rows > len(tokens):
        # The Uzbek training checkpoint contains an extra Russian block
        # after English. Upstream drops it when creating the runtime pack.
        if (
            langs != ["en", "uz-Latn", "uz-Latin-Russian", "uz-Cyrl"]
            or rows != len(tokens) + cfg["lang_size"]
        ):
            raise ValueError("Unexpected TinyASR vocabulary layout")
        start = cfg["shared"] + cfg["lang_size"]
        for key in (
            "decoder.embedding.weight",
            "joiner.output_linear.weight",
            "joiner.output_linear.bias",
        ):
            v = state[key]
            state[key] = torch.cat((v[:start], v[start + cfg["lang_size"] :]))
        state["lang_embed.weight"] = state["lang_embed.weight"][[0, 2, 3, 4]]

    encoder = Encoder(cfg, state["lang_embed.weight"][lang], architecture)
    bias = state.get("lang_dec.weight")
    recurrent = state.get("decoder.lstm.weight_hh_l0")
    decoder = PredictionNet(
        cfg,
        len(tokens),
        bias[lang] if bias is not None else None,
        recurrent.shape[1] if recurrent is not None else 0,
    )
    durations = state.get("joiner.duration_linear.weight")
    joiner = JointNet(
        language_mask(cfg, text, lang, tokens),
        len(durations) if durations is not None else 0,
    )
    # Omit the auxiliary training heads, but load each inference module strictly.
    for module in (encoder, decoder, joiner):
        module.load_state_dict({k: state[k] for k in module.state_dict()})
        module.eval()
    if architecture == "zipformer":
        from scaling_converter import convert_scaled_to_non_scaled
        from zipformer import CompactRelPositionalEncoding

        for module in encoder.encoder.modules():
            if isinstance(
                getattr(module, "encoder_pos", None), CompactRelPositionalEncoding
            ):
                module.encoder_pos = Positions(module.encoder_pos)
        # Use the recipe's inference activations in both PyTorch and ONNX.
        convert_scaled_to_non_scaled(encoder, inplace=True, is_onnx=True)
    return encoder, decoder, joiner, tokens


def export(module, inputs, filename, names, outputs, metadata):
    axes = {name: {0: "N"} for name in names + outputs}
    if filename == "encoder.onnx":
        axes["x"][1] = "T"
        axes["encoder_out"][1] = "T_out"
    # The legacy exporter was the only option before PyTorch 2.5.
    options = {}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        options["dynamo"] = False
    torch.onnx.export(
        module,
        inputs,
        filename,
        input_names=names,
        output_names=outputs,
        dynamic_axes=axes,
        opset_version=17,
        **options,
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
    # Keep the original recipe as the PyTorch test reference.
    inputs = (torch.zeros(1, 203, 80), torch.tensor([203]))
    zipformer = encoder.architecture == "zipformer"
    if not zipformer:
        from zapformer import RelPosScores

        for module in encoder.modules():
            if isinstance(module, RelPosScores):
                module.angular_freq_basis = RelativePositionBasis(
                    module.angular_freq_basis.freqs
                )
    else:
        encoder = torch.jit.trace(encoder, inputs, check_trace=False)

    export(
        encoder,
        inputs,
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
    inputs = (torch.zeros(1, context, dtype=torch.int64),)
    names, outputs = ["y"], ["decoder_out"]
    hidden_size = decoder.decoder.lstm_hidden
    if hidden_size:
        inputs += (torch.zeros(1, 2, hidden_size),)
        names.append("state")
        outputs.append("next_state")
    export(
        decoder,
        inputs,
        "decoder.onnx",
        names,
        outputs,
        {"context_size": context, "vocab_size": len(tokens)},
    )
    export(
        joiner,
        (torch.zeros(1, 512), torch.zeros(1, 512)),
        "joiner.onnx",
        ["encoder_out", "decoder_out"],
        ["logits"],
        {"num_durations": joiner.num_durations},
    )
    quantize(zipformer, hidden_size)

    with open("tokens.txt", "w", encoding="utf-8") as f:
        for idx, token in enumerate(tokens):
            print(token, idx, file=f)


def quantize(zipformer, hidden_size):
    # Quantize linear layers and the decoder embedding. Keep convolutions in
    # FP32 so the models do not require ConvInteger kernels.
    for name in ("encoder", "decoder", "joiner"):
        # Preserve the recurrent prediction network in FP32 across steps.
        if name == "decoder" and hidden_size:
            continue
        output = f"{name}.int8.onnx"
        quantize_dynamic(
            f"{name}.onnx",
            output,
            op_types_to_quantize=(
                ["MatMul", "Gather"] if name == "decoder" else ["MatMul"]
            ),
            per_channel=True,
            # Reduce the signed weight range to avoid saturation on AVX2.
            reduce_range=zipformer or name == "joiner",
            weight_type=(
                QuantType.QUInt8
                if not zipformer and name == "encoder"
                else QuantType.QInt8
            ),
        )
        onnx.checker.check_model(output)


if __name__ == "__main__":
    main()
