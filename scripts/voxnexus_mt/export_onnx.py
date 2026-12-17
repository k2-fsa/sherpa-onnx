#!/usr/bin/env python3
"""Export local VoxNexus weights as encoder/decoder ONNX graphs with KV caches.

Requirements: torch, transformers, safetensors, onnx, onnxruntime, numpy.
Run: python export_onnx.py --output-dir onnx --verify
See ONNX.md for tensor layouts and usage. All exported weights are float32.
"""

import argparse
from datetime import date
from pathlib import Path
import shutil

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from transformers.modeling_outputs import BaseModelOutput

def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return x * cos.unsqueeze(1) + torch.cat((-b, a), dim=-1) * sin.unsqueeze(1)


def attend(attn, q, k, v, allowed):
    # Repeat only for attention, keeping the external cache in compact GQA form.
    groups = attn.num_key_value_groups
    k = k.repeat_interleave(groups, dim=1)
    v = v.repeat_interleave(groups, dim=1)
    scores = torch.matmul(q, k.transpose(-1, -2)) * attn.scaling
    scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
    return torch.matmul(scores.softmax(dim=-1), v)


class EncoderForONNX(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.encoder = model.model.encoder.text_model
        self.cross_attn = nn.ModuleList(
            [layer.self_attn for layer in model.model.decoder.layers]
        )

    def forward(self, tokens, attention_mask):
        x = self.encoder.embed_tokens(tokens)
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        distance = positions[:, None] - positions[None, :]
        valid = attention_mask[:, None, None, :].bool()
        for layer in self.encoder.layers:
            local = layer.attention_type == "sliding_attention"
            window = layer.config.sliding_window
            local_mask = ((distance >= 0) & (distance < (window + 1) // 2)) | (
                (distance < 0) & (-distance < window // 2 + 1)
            )
            allowed = valid & local_mask[None, None] if local else valid
            cos, sin = self.encoder.rotary_emb(x, positions[None], layer.attention_type)
            # Explicit masks avoid Transformers' Python/vmap mask construction in tracing.
            mask = torch.zeros_like(allowed, dtype=x.dtype).masked_fill(
                ~allowed, torch.finfo(x.dtype).min
            )
            x = layer(x, position_embeddings=(cos, sin), attention_mask=mask)
        x = self.encoder.norm(x)
        batch, length, _ = x.shape
        keys, values = [], []
        for attn in self.cross_attn:
            k = attn.k_proj(x).view(batch, length, -1, attn.head_dim).transpose(1, 2)
            keys.append(attn.k_norm(k))
            values.append(
                attn.v_proj(x).view(batch, length, -1, attn.head_dim).transpose(1, 2)
            )
        return torch.stack(keys), torch.stack(values)


class DecoderForONNX(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.decoder = model.model.decoder
        self.lm_head = model.lm_head

    def forward(
        self,
        tokens,
        in_n_layer_self_k_cache,
        in_n_layer_self_v_cache,
        n_layer_cross_k,
        n_layer_cross_v,
        attention_mask,
        offset,
    ):
        x = self.decoder.embed_tokens(tokens)
        batch, length, _ = x.shape
        positions = torch.arange(length, device=x.device) + offset[0]
        total = offset[0] + length
        key_positions = torch.arange(total, device=x.device)
        causal = key_positions[None, :] <= positions[:, None]
        cross_allowed = (
            attention_mask[:, None, None, :].bool().expand(-1, 1, length, -1)
        )
        keys, values = [], []
        for i, layer in enumerate(self.decoder.layers):
            attn = layer.self_attn
            h = layer.pre_self_attn_layernorm(x)
            q = attn.q_norm(
                attn.q_proj(h).view(batch, length, -1, attn.head_dim).transpose(1, 2)
            )
            k = attn.k_norm(
                attn.k_proj(h).view(batch, length, -1, attn.head_dim).transpose(1, 2)
            )
            v = attn.v_proj(h).view(batch, length, -1, attn.head_dim).transpose(1, 2)
            cos, sin = self.decoder.rotary_emb(h, positions[None], layer.attention_type)
            q, k = rotate(q, cos, sin), rotate(k, cos, sin)
            out_k = in_n_layer_self_k_cache[i].clone()
            out_v = in_n_layer_self_v_cache[i].clone()
            out_k[:, :, offset[0] : total, :] = k
            out_v[:, :, offset[0] : total, :] = v
            keys.append(out_k)
            values.append(out_v)
            allowed = causal
            if layer.attention_type == "sliding_attention":
                allowed = allowed & (
                    key_positions[None, :]
                    > positions[:, None] - layer.config.sliding_window
                )
            allowed = allowed[None, None].expand(batch, 1, -1, -1)
            allowed = torch.cat((allowed, cross_allowed), dim=-1)
            merged_k = torch.cat((out_k[:, :, :total], n_layer_cross_k[i]), dim=2)
            merged_v = torch.cat((out_v[:, :, :total], n_layer_cross_v[i]), dim=2)
            h = attend(attn, q, merged_k, merged_v, allowed)
            h = attn.o_proj(h.transpose(1, 2).reshape(batch, length, -1))
            x = x + layer.post_self_attn_layernorm(h)
            h = layer.mlp(layer.pre_feedforward_layernorm(x))
            x = x + layer.post_feedforward_layernorm(h)
        logits = self.lm_head(self.decoder.norm(x))
        return logits, torch.stack(keys), torch.stack(values)


def cache_shape(model, batch, capacity):
    c = model.config.decoder
    return (c.num_hidden_layers, batch, c.num_key_value_heads, capacity, c.head_dim)


def count_text_parameters(model):
    seen = set()
    total = 0
    for module in (model.model.encoder.text_model, model.model.decoder, model.lm_head):
        for parameter in module.parameters():
            if id(parameter) not in seen:
                seen.add(id(parameter))
                total += parameter.numel()
    return total


def metadata(path, model, capacity):
    import onnx

    graph = onnx.load(path, load_external_data=False)
    c = model.config.decoder
    values = {
        "model_type": "voxnexus-mt",
        "model_name": "sherpa-onnx-VoxNexus-MT-0.6B",
        "version": "1",
        "num_decoder_layers": c.num_hidden_layers,
        "num_key_value_heads": c.num_key_value_heads,
        "head_dim": c.head_dim,
        "cache_capacity": capacity,
        "vocab_size": c.vocab_size,
        "batch_size": "dynamic",
        "bos_token_id": model.config.bos_token_id,
        "eos_token_id": model.config.eos_token_id,
        "decoder_start_token_id": model.config.decoder_start_token_id,
        "license": "VoxNexus MT Community License 1.0; Gemma Terms of Use",
        "modification": "Converted to ONNX with explicit KV caches by sherpa-onnx contributors",
    }
    onnx.helper.set_model_props(graph, {k: str(v) for k, v in values.items()})
    graph.doc_string = values["modification"]
    onnx.save(graph, path)
    onnx.checker.check_model(str(path))


@torch.inference_mode()
def verify(model, encoder, decoder, output_dir, capacity):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = torch.get_num_threads()
    enc_session = ort.InferenceSession(
        str(output_dir / "encoder.onnx"), options, providers=["CPUExecutionProvider"]
    )
    dec_session = ort.InferenceSession(
        str(output_dir / "decoder.onnx"), options, providers=["CPUExecutionProvider"]
    )
    # Different lengths from the export trace, padding, cached steps,
    # multi-token decoding, and the local attention boundary.
    for batch, source_length, chunks in [
        (1, 11, [3, 1, 2]),
        (2, 17, [1, 2]),
        (1, 515, [1]),
    ]:
        tokens = torch.randint(10, 1000, (batch, source_length))
        mask = torch.ones_like(tokens)
        mask[:, -2:] = 0
        if batch > 1:
            mask[1, -5:] = 0
        ref_hidden = model.model.encoder(
            input_ids=tokens, attention_mask=mask
        ).last_hidden_state
        expected_cross = []
        for field in ("k", "v"):
            tensors = []
            for layer in model.model.decoder.layers:
                a = layer.self_attn
                t = (
                    getattr(a, f"{field}_proj")(ref_hidden)
                    .view(batch, source_length, -1, a.head_dim)
                    .transpose(1, 2)
                )
                tensors.append(a.k_norm(t) if field == "k" else t)
            expected_cross.append(torch.stack(tensors))
        cross = encoder(tokens, mask)
        ort_cross = enc_session.run(
            None, {"tokens": tokens.numpy(), "attention_mask": mask.numpy()}
        )
        for expected, actual, exported in zip(expected_cross, cross, ort_cross):
            torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-4)
            np.testing.assert_allclose(exported, expected.numpy(), atol=3e-4, rtol=3e-4)
        shape = cache_shape(model, batch, capacity)
        k, v = torch.zeros(shape), torch.zeros(shape)
        ort_k, ort_v = k.numpy(), v.numpy()
        prefix = torch.empty(batch, 0, dtype=torch.long)
        offset = 0
        for count in chunks:
            step_tokens = torch.randint(10, 1000, (batch, count))
            prefix = torch.cat((prefix, step_tokens), dim=1)
            reference = model(
                encoder_outputs=BaseModelOutput(last_hidden_state=ref_hidden),
                attention_mask=mask,
                decoder_input_ids=prefix,
                use_cache=False,
            ).logits[:, -count:]
            step = torch.tensor([offset], dtype=torch.long)
            logits, k, v = decoder(step_tokens, k, v, *cross, mask, step)
            feeds = dict(
                zip(
                    [x.name for x in dec_session.get_inputs()],
                    [
                        step_tokens.numpy(),
                        ort_k,
                        ort_v,
                        *ort_cross,
                        mask.numpy(),
                        step.numpy(),
                    ],
                )
            )
            ort_logits, ort_k, ort_v = dec_session.run(None, feeds)
            torch.testing.assert_close(logits, reference, atol=5e-4, rtol=5e-4)
            np.testing.assert_allclose(
                ort_logits, reference.numpy(), atol=8e-4, rtol=8e-4
            )
            np.testing.assert_allclose(ort_k, k.numpy(), atol=3e-4, rtol=3e-4)
            np.testing.assert_allclose(ort_v, v.numpy(), atol=3e-4, rtol=3e-4)
            offset += count
        print(
            f"Verified batch={batch}, source={source_length}, decoder chunks={chunks}",
            flush=True,
        )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir", type=Path, default=Path(__file__).resolve().parent
    )
    parser.add_argument("--output-dir", type=Path, default=Path("onnx"))
    parser.add_argument("--cache-capacity", type=int, default=512)
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.cache_capacity < 8:
        parser.error("--cache-capacity must be at least 8")
    torch.set_num_threads(args.num_threads)
    torch.manual_seed(0)
    import sys

    sys.path.insert(0, str(args.model_dir.resolve()))
    from hf_textonly import register_t5gemma2_text_only

    register_t5gemma2_text_only()
    model = (
        AutoModelForSeq2SeqLM.from_pretrained(
            args.model_dir,
            dtype=torch.float32,
            attn_implementation="eager",
            local_files_only=True,
        )
        .float()
        .eval()
    )
    parameters = count_text_parameters(model)
    print(
        f"Text-only parameters (unique encoder, decoder, LM head): "
        f"{parameters:,} ({parameters / 1e6:.3f}M)",
        flush=True,
    )
    encoder, decoder = EncoderForONNX(model).eval(), DecoderForONNX(model).eval()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokens = torch.tensor([[2, 10, 11, 12, 13, 1]])
    mask = torch.ones_like(tokens)
    cross = encoder(tokens, mask)
    shape = cache_shape(model, 1, args.cache_capacity)
    common = dict(opset_version=17, dynamo=False, do_constant_folding=True)
    print("Exporting encoder...", flush=True)
    torch.onnx.export(
        encoder,
        (tokens, mask),
        str(args.output_dir / "encoder.onnx"),
        input_names=["tokens", "attention_mask"],
        output_names=["n_layer_cross_k", "n_layer_cross_v"],
        dynamic_axes={
            "tokens": {0: "batch", 1: "source_length"},
            "attention_mask": {0: "batch", 1: "source_length"},
            "n_layer_cross_k": {1: "batch", 3: "source_length"},
            "n_layer_cross_v": {1: "batch", 3: "source_length"},
        },
        **common,
    )
    print("Exporting decoder...", flush=True)
    inputs = [
        "tokens",
        "in_n_layer_self_k_cache",
        "in_n_layer_self_v_cache",
        "n_layer_cross_k",
        "n_layer_cross_v",
        "attention_mask",
        "offset",
    ]
    outputs = ["logits", "out_n_layer_self_k_cache", "out_n_layer_self_v_cache"]
    axes = {
        "tokens": {0: "batch", 1: "n_tokens"},
        "logits": {0: "batch", 1: "n_tokens"},
        "attention_mask": {0: "batch", 1: "source_length"},
    }
    axes.update({name: {1: "batch"} for name in inputs[1:3] + outputs[1:]})
    axes.update({name: {1: "batch", 3: "source_length"} for name in inputs[3:5]})
    torch.onnx.export(
        decoder,
        (
            tokens[:, :2],
            torch.zeros(shape),
            torch.zeros(shape),
            *cross,
            mask,
            torch.tensor([0], dtype=torch.long),
        ),
        str(args.output_dir / "decoder.onnx"),
        input_names=inputs,
        output_names=outputs,
        dynamic_axes=axes,
        **common,
    )
    for name in ("encoder.onnx", "decoder.onnx"):
        metadata(args.output_dir / name, model, args.cache_capacity)
        print(
            f"{args.output_dir / name}: "
            f"{(args.output_dir / name).stat().st_size / 2**30:.3f} GiB",
            flush=True,
        )
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    tokenizer.save_pretrained(args.output_dir)
    for name in ("LICENSE", "GEMMA_TERMS", "NOTICE"):
        shutil.copyfile(args.model_dir / name, args.output_dir / name)
    with (args.output_dir / "NOTICE").open("a") as f:
        f.write(
            f"\nDerivative: sherpa-onnx-VoxNexus-MT-0.6B\n"
            f"Modified by sherpa-onnx contributors on {date.today()}: "
            "converted to float32 ONNX encoder/decoder graphs with explicit KV caches.\n"
        )
    if args.verify:
        verify(model, encoder, decoder, args.output_dir, args.cache_capacity)
    print(f"Export complete: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
