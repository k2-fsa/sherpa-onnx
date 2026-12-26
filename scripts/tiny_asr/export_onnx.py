#!/usr/bin/env python3
"""Export a fixed-language, full-context TinyASR Zapformer (TZF7)."""

import argparse
import json
from pathlib import Path

import onnx
import torch
from safetensors.torch import load_file
from torch import nn

from decoder import Decoder
from joiner import Joiner
from zap_subsampling import Conv2dSubsampling
from zapformer import Zapformer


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
        x, x_lens = self.encoder_embed(x, x_lens)
        mask = torch.arange(x.size(1)) >= x_lens.unsqueeze(1)
        x, x_lens = self.encoder(
            (x + self.lang).transpose(0, 1), x_lens, mask, aux_loss_scale=0.0
        )
        return x.transpose(0, 1), x_lens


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
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, encoder_out, decoder_out):
        logits, durations = self.joiner.forward_tdt(encoder_out, decoder_out)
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
    # The recipe slices a precomputed relative-position table during tracing.
    encoder.encoder.warmup_angular_freq_bases(4096, 0, "cpu")
    export(
        encoder,
        (torch.zeros(1, 203, 80), torch.tensor([203])),
        "encoder.onnx",
        ["x", "x_lens"],
        ["encoder_out", "encoder_out_lens"],
        {
            "model_type": "zapformer",
            "language": args.language,
            "author": "TelegramMessenger",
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
    with open("tokens.txt", "w", encoding="utf-8") as f:
        for idx, token in enumerate(tokens):
            print(token, idx, file=f)


if __name__ == "__main__":
    main()
