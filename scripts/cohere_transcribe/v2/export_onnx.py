# Copyright 2026 Agoro Oluwatimilehin (agorotimilehin05@gmail.com)
"""Export Cohere Transcribe 2.0 nano to ONNX (encoder + decoder).

Matches the sherpa-onnx OfflineCohereTranscribeModel tensor contract
(same as the existing Cohere Transcribe v1 model):
  encoder: mel (batch, 128, T) -> n_layer_cross_k/v (4, batch, T', 1024)
  decoder: tokens, in_n_layer_self_{k,v}_cache (4, batch, 4, S, 128),
           n_layer_cross_{k,v} (4, batch, T', 1024), offset
         -> logits, out_n_layer_self_{k,v}_cache

The HuggingFace checkpoint (CohereLabs/cohere-transcribe-2.0-nano,
model_type cohere_asr_v2) needs transformers >= 5.27.0.

Requirements:
    pip install "torch" "transformers>=5.27.0" onnx onnxruntime soundfile

Usage:
    python export_onnx.py --model-dir /tmp/cohere-v2-model --output-dir ./onnx
    python export_onnx.py --model-dir /tmp/cohere-v2-model --output-dir ./onnx --quantize
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Encoder wrapper: mel features -> pre-computed cross K/V per decoder layer
#
# sherpa-onnx feeds the encoder with (batch, 128, T) log-mel features.
# The HF encoder expects (batch, T, 128), hence the transpose.
# Cross-attention K/V (including per-head k_norm) are pre-computed here,
# with the heads folded, so the decoder sees (batch, T', 1024) per layer.
# ---------------------------------------------------------------------------
class EncoderForONNX(nn.Module):
    def __init__(self, model):
        super().__init__()
        hf_decoder_layers = model.model.decoder.layers
        self.encoder = model.model.encoder
        self.projector = model.model.multi_modal_projector
        self.cross_k_projs = nn.ModuleList(
            [layer.encoder_attn.k_proj for layer in hf_decoder_layers]
        )
        self.cross_k_norms = nn.ModuleList(
            [layer.encoder_attn.k_norm for layer in hf_decoder_layers]
        )
        self.cross_v_projs = nn.ModuleList(
            [layer.encoder_attn.v_proj for layer in hf_decoder_layers]
        )
        first_cross_attn = hf_decoder_layers[0].encoder_attn
        self.cross_head_dim = first_cross_attn.head_dim
        # MHA cross-attention stores no num_attention_heads; derive it
        self.num_cross_heads = (
            first_cross_attn.q_proj.out_features // self.cross_head_dim
        )

    def forward(self, mel):
        # mel: (batch, 128, T) -- log-mel features, sherpa-onnx layout
        x = mel.transpose(1, 2).contiguous()
        # x: (batch, T, 128)
        batch = x.shape[0]
        enc_out = self.encoder(x).last_hidden_state
        # enc_out: (batch, T', 768)
        h = self.projector(enc_out)
        # h: (batch, T', 1024)

        cross_k_list = []
        cross_v_list = []
        for k_proj, k_norm, v_proj in zip(
            self.cross_k_projs, self.cross_k_norms, self.cross_v_projs
        ):
            # (batch, T', num_heads * head_dim) -> per-head RMS norm
            k = k_norm(
                k_proj(h).view(batch, -1, self.num_cross_heads, self.cross_head_dim)
            )
            # fold the heads back: (batch, T', 1024)
            cross_k_list.append(k.reshape(batch, -1, 1024))
            cross_v_list.append(v_proj(h))

        n_layer_cross_k = torch.stack(cross_k_list, dim=0)
        n_layer_cross_v = torch.stack(cross_v_list, dim=0)
        return n_layer_cross_k, n_layer_cross_v


def _rotate_half(x):
    d = x.shape[-1] // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


# ---------------------------------------------------------------------------
# Decoder wrapper: tokens + caches -> logits + updated caches
#
# v2 decoder specifics handled here:
#   - RoPE instead of learned position embeddings
#   - GQA self-attention (8 query heads, 4 kv heads): kv heads are repeated
#   - per-head QK RMS normalization on self- and cross-attention
#   - SwiGLU feed-forward, RMSNorm everywhere
# ---------------------------------------------------------------------------
class DecoderLayerForONNX(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self_attn = layer.self_attn
        self.self_q_proj = self_attn.q_proj
        self.self_k_proj = self_attn.k_proj
        self.self_v_proj = self_attn.v_proj
        self.self_o_proj = self_attn.o_proj
        self.self_q_norm = self_attn.q_norm
        self.self_k_norm = self_attn.k_norm
        self.head_dim = self_attn.head_dim
        # the attention modules store no head counts; derive them from shapes
        self.num_heads = self_attn.q_proj.out_features // self.head_dim
        self.num_kv_heads = self_attn.k_proj.out_features // self.head_dim
        self.scale = self_attn.scaling

        cross_attn = layer.encoder_attn
        self.cross_q_proj = cross_attn.q_proj
        self.cross_o_proj = cross_attn.o_proj
        self.cross_q_norm = cross_attn.q_norm
        self.cross_head_dim = cross_attn.head_dim
        self.cross_num_heads = cross_attn.q_proj.out_features // self.cross_head_dim
        self.cross_scale = cross_attn.scaling

        self.input_layernorm = layer.input_layernorm
        self.post_attention_layernorm = layer.post_attention_layernorm
        self.final_layernorm = layer.final_layernorm

        self.gate_proj = layer.mlp.gate_proj
        self.up_proj = layer.mlp.up_proj
        self.down_proj = layer.mlp.down_proj
        self.act_fn = layer.mlp.act_fn

    def forward(
        self,
        hidden_states,  # (batch, n_tokens, 1024)
        cross_k,  # (batch, T', 1024) pre-computed, k_norm applied
        cross_v,  # (batch, T', 1024) pre-computed
        in_self_k_cache,  # (batch, 4, S, 128)
        in_self_v_cache,  # (batch, 4, S, 128)
        cos,  # (batch, 1, n_tokens, 128)
        sin,  # (batch, 1, n_tokens, 128)
        self_attention_mask,  # (batch, 1, n_tokens, total_kv_len)
        offset,  # scalar int64
    ):
        batch, n_tokens, _ = hidden_states.shape

        # --- Self-attention with KV cache ---
        residual = hidden_states
        h = self.input_layernorm(hidden_states)

        q = self.self_q_norm(
            self.self_q_proj(h).view(batch, n_tokens, self.num_heads, self.head_dim)
        ).transpose(1, 2)
        k = self.self_k_norm(
            self.self_k_proj(h).view(batch, n_tokens, self.num_kv_heads, self.head_dim)
        ).transpose(1, 2)
        v = (
            self.self_v_proj(h)
            .view(batch, n_tokens, self.num_kv_heads, self.head_dim)
            .transpose(1, 2)
        )

        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin

        out_self_k_cache = in_self_k_cache.clone()
        out_self_v_cache = in_self_v_cache.clone()
        out_self_k_cache[:, :, offset : offset + n_tokens, :] = k
        out_self_v_cache[:, :, offset : offset + n_tokens, :] = v

        total_kv_len = offset + n_tokens
        # GQA: repeat kv heads to match query heads
        repeat = self.num_heads // self.num_kv_heads
        cached_k = out_self_k_cache[:, :, :total_kv_len, :].repeat_interleave(
            repeat, dim=1
        )
        cached_v = out_self_v_cache[:, :, :total_kv_len, :].repeat_interleave(
            repeat, dim=1
        )

        attn_out = torch.nn.functional.scaled_dot_product_attention(
            q,
            cached_k,
            cached_v,
            attn_mask=self_attention_mask[:, :, :, :total_kv_len],
            dropout_p=0.0,
            scale=self.scale,
        )
        attn_out = attn_out.transpose(1, 2).reshape(batch, n_tokens, -1)
        hidden_states = residual + self.self_o_proj(attn_out)

        # --- Cross-attention (K/V pre-computed by the encoder) ---
        residual = hidden_states
        h = self.post_attention_layernorm(hidden_states)
        cross_q = self.cross_q_norm(
            self.cross_q_proj(h).view(
                batch, n_tokens, self.cross_num_heads, self.cross_head_dim
            )
        ).transpose(1, 2)
        t = cross_k.shape[1]
        cross_k_heads = cross_k.view(
            batch, t, self.cross_num_heads, self.cross_head_dim
        ).transpose(1, 2)
        cross_v_heads = cross_v.view(
            batch, t, self.cross_num_heads, self.cross_head_dim
        ).transpose(1, 2)
        cross_out = torch.nn.functional.scaled_dot_product_attention(
            cross_q,
            cross_k_heads,
            cross_v_heads,
            dropout_p=0.0,
            scale=self.cross_scale,
        )
        cross_out = cross_out.transpose(1, 2).reshape(batch, n_tokens, -1)
        hidden_states = residual + self.cross_o_proj(cross_out)

        # --- SwiGLU feed-forward ---
        residual = hidden_states
        h = self.final_layernorm(hidden_states)
        hidden_states = residual + self.down_proj(
            self.act_fn(self.gate_proj(h)) * self.up_proj(h)
        )

        return hidden_states, out_self_k_cache, out_self_v_cache


class DecoderForONNX(nn.Module):
    def __init__(self, model):
        super().__init__()
        decoder = model.model.decoder
        self.embed_tokens = decoder.embed_tokens
        self.rotary_emb = decoder.rotary_emb
        self.layers = nn.ModuleList(
            [DecoderLayerForONNX(layer) for layer in decoder.layers]
        )
        self.norm = decoder.norm
        self.proj_out = model.proj_out
        self.num_layers = len(self.layers)

    def forward(
        self,
        tokens,  # (batch, n_tokens) int64
        in_n_layer_self_k_cache,  # (4, batch, 4, S, 128)
        in_n_layer_self_v_cache,  # (4, batch, 4, S, 128)
        n_layer_cross_k,  # (4, batch, T', 1024)
        n_layer_cross_v,  # (4, batch, T', 1024)
        offset,  # scalar int64
    ):
        batch, n_tokens = tokens.shape

        position_ids = torch.arange(offset, offset + n_tokens, device=tokens.device)
        position_ids = position_ids.unsqueeze(0).expand(batch, -1)

        hidden_states = self.embed_tokens(tokens)

        cos, sin = self.rotary_emb(hidden_states, position_ids)
        # rotary_emb returns (batch, n_tokens, 128); align with (batch, H, n_tokens, 128)
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)

        total_kv_len = offset + n_tokens
        query_positions = torch.arange(
            offset, offset + n_tokens, device=tokens.device
        ).unsqueeze(1)
        key_positions = torch.arange(total_kv_len, device=tokens.device).unsqueeze(0)
        causal_mask = key_positions > query_positions  # True = masked
        self_attention_mask = torch.zeros(
            (batch, 1, n_tokens, total_kv_len),
            device=tokens.device,
            dtype=hidden_states.dtype,
        )
        self_attention_mask.masked_fill_(
            causal_mask.unsqueeze(0).unsqueeze(0), float("-inf")
        )

        out_k_caches = []
        out_v_caches = []
        for i, layer in enumerate(self.layers):
            hidden_states, out_k, out_v = layer(
                hidden_states=hidden_states,
                cross_k=n_layer_cross_k[i],
                cross_v=n_layer_cross_v[i],
                in_self_k_cache=in_n_layer_self_k_cache[i],
                in_self_v_cache=in_n_layer_self_v_cache[i],
                cos=cos,
                sin=sin,
                self_attention_mask=self_attention_mask,
                offset=offset,
            )
            out_k_caches.append(out_k)
            out_v_caches.append(out_v)

        hidden_states = self.norm(hidden_states)
        logits = self.proj_out(hidden_states)

        out_n_layer_self_k_cache = torch.stack(out_k_caches, dim=0)
        out_n_layer_self_v_cache = torch.stack(out_v_caches, dim=0)

        return logits, out_n_layer_self_k_cache, out_n_layer_self_v_cache


# ---------------------------------------------------------------------------
# tokens.txt generation from the HF tokenizer.json
# ---------------------------------------------------------------------------
def generate_tokens_txt(model_dir, output_path):
    """Generate sherpa-onnx tokens.txt from tokenizer.json."""
    with open(os.path.join(model_dir, "tokenizer.json"), encoding="utf-8") as f:
        tokenizer = json.load(f)

    vocab = dict(tokenizer["model"]["vocab"])

    # added_tokens carry the authoritative ids for special tokens
    for entry in tokenizer.get("added_tokens", []):
        vocab[entry["content"]] = entry["id"]

    id_to_token = {}
    for tok, idx in vocab.items():
        # keep the first token for a duplicated id, matching the old scan
        # which returned the first match
        id_to_token.setdefault(idx, tok)

    max_id = max(vocab.values())
    with open(output_path, "w", encoding="utf-8") as f:
        for i in range(max_id + 1):
            token = id_to_token.get(i, f"<unused_{i}>")
            f.write(f"{token} {i}\n")

    print(f"Wrote {max_id + 1} tokens to {output_path}")


def add_meta_data(filename, meta_data):
    import onnx

    model = onnx.load(filename)
    while len(model.metadata_props):
        model.metadata_props.pop()

    for key, value in meta_data.items():
        meta = model.metadata_props.add()
        meta.key = key
        meta.value = str(value)

    onnx.save(model, filename)


# ---------------------------------------------------------------------------
# INT8 quantization: dynamic QInt8, per-channel, MatMul-only.
# The encoder SwiGLU down_proj MatMuls are accuracy-sensitive and excluded.
# ---------------------------------------------------------------------------
def quantize_int8(input_path, output_path, exclude_substrings=("down_proj",)):
    from onnxruntime.quantization import QuantType, quantize_dynamic

    import onnx

    model = onnx.load(input_path)
    exclude = set()
    for node in model.graph.node:
        if node.op_type != "MatMul":
            continue
        # NOTE: match the node name, not just its inputs: constant folding
        # renames weight initializers to onnx::MatMul_NNNN, so the layer path
        # (e.g. .../feed_forward1/down_proj/...) survives only in node names.
        names = [node.name] + list(node.input)
        if any(s in name for name in names for s in exclude_substrings):
            exclude.add(node.name)
    del model

    if exclude:
        print(f"  excluding {len(exclude)} MatMul node(s) from quantization")
    print(f"  INT8: {input_path} -> {output_path}")
    quantize_dynamic(
        model_input=input_path,
        model_output=output_path,
        op_types_to_quantize=["MatMul"],
        nodes_to_exclude=sorted(exclude),
        per_channel=True,
        weight_type=QuantType.QInt8,
    )
    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"  Output: {size_mb:.1f} MB")


# ---------------------------------------------------------------------------
# Main export logic
# ---------------------------------------------------------------------------
NUM_DECODER_LAYERS = 4
NUM_KV_HEADS = 4
HEAD_DIM = 128
HIDDEN_SIZE = 1024
MAX_SEQ_LEN = 1024


def export_encoder(model, output_dir, opset_version=17, add_meta=True):
    print("Wrapping encoder...")
    encoder = EncoderForONNX(model)
    encoder.eval()

    # Dummy input: (batch=1, 128 mel bins, T=1000 frames) ~= 10 s of audio
    dummy_mel = torch.randn(1, 128, 1000, dtype=torch.float32)

    output_path = os.path.join(output_dir, "cohere-encoder.onnx")
    print(f"Exporting encoder to {output_path}...")

    with torch.no_grad():
        torch.onnx.export(
            encoder,
            (dummy_mel,),
            output_path,
            input_names=["mel"],
            output_names=["n_layer_cross_k", "n_layer_cross_v"],
            dynamic_axes={
                "mel": {0: "batch", 2: "T"},
                "n_layer_cross_k": {1: "batch", 2: "T_enc"},
                "n_layer_cross_v": {1: "batch", 2: "T_enc"},
            },
            opset_version=opset_version,
            do_constant_folding=True,
            dynamo=False,
        )
    if add_meta:
        add_meta_data(output_path, {"model_type": "cohere-transcribe-2.0-nano"})
    print(f"Encoder exported: {output_path}")
    return output_path


def export_decoder(model, output_dir, opset_version=17, add_meta=True):
    print("Wrapping decoder...")
    decoder = DecoderForONNX(model)
    decoder.eval()

    batch = 1
    n_tokens = 6  # the v2 prompt has 6 tokens
    t_enc = 125  # encoder output length for ~10 s of audio
    offset = torch.tensor(0, dtype=torch.int64)

    dummy_tokens = torch.zeros(batch, n_tokens, dtype=torch.int64)
    dummy_self_k_cache = torch.zeros(
        NUM_DECODER_LAYERS, batch, NUM_KV_HEADS, MAX_SEQ_LEN, HEAD_DIM
    )
    dummy_self_v_cache = torch.zeros(
        NUM_DECODER_LAYERS, batch, NUM_KV_HEADS, MAX_SEQ_LEN, HEAD_DIM
    )
    dummy_cross_k = torch.zeros(NUM_DECODER_LAYERS, batch, t_enc, HIDDEN_SIZE)
    dummy_cross_v = torch.zeros(NUM_DECODER_LAYERS, batch, t_enc, HIDDEN_SIZE)

    output_path = os.path.join(output_dir, "cohere-decoder.onnx")
    print(f"Exporting decoder to {output_path}...")

    with torch.no_grad():
        torch.onnx.export(
            decoder,
            (
                dummy_tokens,
                dummy_self_k_cache,
                dummy_self_v_cache,
                dummy_cross_k,
                dummy_cross_v,
                offset,
            ),
            output_path,
            input_names=[
                "tokens",
                "in_n_layer_self_k_cache",
                "in_n_layer_self_v_cache",
                "n_layer_cross_k",
                "n_layer_cross_v",
                "offset",
            ],
            output_names=[
                "logits",
                "out_n_layer_self_k_cache",
                "out_n_layer_self_v_cache",
            ],
            dynamic_axes={
                "tokens": {0: "batch", 1: "n_tokens"},
                "in_n_layer_self_k_cache": {1: "batch"},
                "in_n_layer_self_v_cache": {1: "batch"},
                "n_layer_cross_k": {1: "batch", 2: "T_enc"},
                "n_layer_cross_v": {1: "batch", 2: "T_enc"},
                "logits": {0: "batch", 1: "n_tokens"},
                "out_n_layer_self_k_cache": {1: "batch"},
                "out_n_layer_self_v_cache": {1: "batch"},
            },
            opset_version=opset_version,
            do_constant_folding=True,
            dynamo=False,
        )
    if add_meta:
        add_meta_data(output_path, {"model_type": "cohere-transcribe-2.0-nano"})
    print(f"Decoder exported: {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Export Cohere Transcribe 2.0 nano to ONNX for sherpa-onnx"
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=".",
        help="Directory with the HuggingFace checkpoint",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./onnx",
        help="Output directory for ONNX files",
    )
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    parser.add_argument("--skip-encoder", action="store_true")
    parser.add_argument("--skip-decoder", action="store_true")
    parser.add_argument("--skip-tokens", action="store_true")
    parser.add_argument(
        "--quantize",
        action="store_true",
        help="Also produce INT8 quantized models (dynamic QInt8, per-channel, MatMul-only)",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if not args.skip_tokens:
        print("=== Generating tokens.txt ===")
        generate_tokens_txt(args.model_dir, os.path.join(args.output_dir, "tokens.txt"))

    encoder_path, decoder_path = None, None
    if not (args.skip_encoder and args.skip_decoder):
        print("=== Loading model ===")
        from transformers import AutoModelForSpeechSeq2Seq

        # float32 to match the reference decoding (see tests/samples.json)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            args.model_dir, dtype=torch.float32
        )
        model.eval()

        # metadata is added after the model is freed: onnx.load() of the
        # ~1.4 GB encoder needs the RAM back
        pending_meta_data = []
        if not args.skip_encoder:
            print("\n=== Exporting Encoder ===")
            encoder_path = export_encoder(
                model, args.output_dir, args.opset, add_meta=False
            )
            pending_meta_data.append(encoder_path)

        if not args.skip_decoder:
            print("\n=== Exporting Decoder ===")
            decoder_path = export_decoder(
                model, args.output_dir, args.opset, add_meta=False
            )
            pending_meta_data.append(decoder_path)

        print("Freeing the torch model before the metadata/quantize steps...")
        del model
        import gc

        gc.collect()

        for path in pending_meta_data:
            add_meta_data(path, {"model_type": "cohere-transcribe-2.0-nano"})

    if args.quantize:
        if encoder_path is not None:
            print("\n=== Quantizing Encoder (INT8) ===")
            quantize_int8(
                encoder_path,
                os.path.join(args.output_dir, "cohere-encoder.int8.onnx"),
            )
        if decoder_path is not None:
            print("\n=== Quantizing Decoder (INT8) ===")
            # Besides the SwiGLU down_proj MatMuls, the decoder self-attention
            # query/key projections are also excluded: their errors are
            # amplified by the softmax and derail greedy decoding on hard
            # clips (e.g. zh). Verified by decoding tests/audio/*.wav.
            quantize_int8(
                decoder_path,
                os.path.join(args.output_dir, "cohere-decoder.int8.onnx"),
                exclude_substrings=("down_proj", "self_q_proj", "self_k_proj"),
            )

    print("\n=== Done ===")
    print(f"Output files in: {args.output_dir}/")


if __name__ == "__main__":
    main()
