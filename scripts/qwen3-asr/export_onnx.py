#!/usr/bin/env python3
# Copyright (c) 2026 Tran Hoai Phu. Apache-2.0.
"""Export native Hugging Face Qwen3-ASR checkpoints (e.g. Reson8/Rumble-2-Flash)
to single-file ONNX models compatible with sherpa-onnx's OfflineQwen3AsrModel:

  - conv_frontend.onnx
  - encoder.onnx / encoder.int8.onnx
  - decoder.onnx / decoder.int8.onnx
  - tokenizer/{vocab.json,merges.txt,tokenizer_config.json,tokenizer.json,config.json}

Loads weights directly from config.json + model.safetensors without requiring
bleeding-edge transformers versions. Each exported FP32 graph is written as a
single protobuf and must fit under the 2 GiB ONNX protobuf limit.
"""

import argparse
import json
import math
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnx import helper, numpy_helper
from safetensors.torch import load_file
from torch.onnx import operators as onnx_ops


def _conv_out_len_3x_stride2(n: int) -> int:
    x = int(n)
    x = (x + 1) // 2
    x = (x + 1) // 2
    x = (x + 1) // 2
    return int(x)


class SinusoidsPositionEmbedding(nn.Module):
    def __init__(self, length: int, channels: int, max_timescale: float = 10000.0):
        super().__init__()
        if channels % 2 != 0:
            raise ValueError("SinusoidsPositionEmbedding needs even channels")
        log_inc = math.log(max_timescale) / (channels // 2 - 1)
        inv_timescales = torch.exp(-log_inc * torch.arange(channels // 2).float())
        scaled_time = torch.arange(length, dtype=torch.float32).unsqueeze(
            1
        ) * inv_timescales.unsqueeze(0)
        self.register_buffer(
            "positional_embedding",
            torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=1),
            persistent=False,
        )


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(
            x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps
        )
        return (normed * self.weight.float()).to(dtype=x.dtype)


class ConvFrontend(nn.Module):
    def __init__(self, audio_cfg: Dict[str, Any], chunk_size: int = 100):
        super().__init__()
        h = int(audio_cfg["downsample_hidden_size"])
        d_model = int(audio_cfg["d_model"])
        num_mel = int(audio_cfg["num_mel_bins"])
        self.n_window = int(audio_cfg.get("n_window", 50))
        self.n_window_infer = int(audio_cfg.get("n_window_infer", 800))
        self.chunk_size = (
            int(chunk_size) if int(chunk_size) > 0 else max(1, self.n_window * 2)
        )

        self.conv2d1 = nn.Conv2d(1, h, kernel_size=3, stride=2, padding=1)
        self.conv2d2 = nn.Conv2d(h, h, kernel_size=3, stride=2, padding=1)
        self.conv2d3 = nn.Conv2d(h, h, kernel_size=3, stride=2, padding=1)
        freq_out = _conv_out_len_3x_stride2(num_mel)
        self.conv_out = nn.Linear(h * freq_out, d_model, bias=False)

        self.tokens_per_chunk = _conv_out_len_3x_stride2(self.chunk_size)
        base = max(1, self.n_window * 2)
        ratio = max(1, self.n_window_infer // base)
        self.window_aftercnn = int(self.tokens_per_chunk * ratio)

    def forward(self, mel_bt_f: torch.Tensor) -> torch.Tensor:
        b, t, fdim = mel_bt_f.shape
        cs = self.chunk_size
        pad_len = (cs - (t % cs)) % cs
        mel_bt_f = F.pad(mel_bt_f, (0, 0, 0, pad_len))
        t_pad = t + pad_len
        num_chunks = t_pad // cs

        x = mel_bt_f.view(b * num_chunks, cs, fdim).transpose(1, 2).unsqueeze(1)
        x = F.gelu(self.conv2d1(x))
        x = F.gelu(self.conv2d2(x))
        x = F.gelu(self.conv2d3(x))

        bn, c, freq, tn = x.shape
        x = x.permute(0, 3, 1, 2).contiguous().view(bn, tn, c * freq)
        x = self.conv_out(x)
        return x.view(b, num_chunks * tn, -1)


class AudioEncoderAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = int(d_model // num_heads)
        self.scale = float(self.head_dim**-0.5)
        self.q_proj = nn.Linear(d_model, d_model, bias=True)
        self.k_proj = nn.Linear(d_model, d_model, bias=True)
        self.v_proj = nn.Linear(d_model, d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=True)

    def forward(
        self, x: torch.Tensor, key_mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        if key_mask is not None:
            km = key_mask.to(dtype=scores.dtype).unsqueeze(1).unsqueeze(2)
            scores = scores + (1.0 - km) * (-1e4)

        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)
        out = (
            out.transpose(1, 2).contiguous().view(b, t, self.num_heads * self.head_dim)
        )
        out = self.out_proj(out)
        if key_mask is not None:
            out = out * key_mask.unsqueeze(-1).to(dtype=out.dtype)
        return out


class AudioEncoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, ffn_dim: int):
        super().__init__()
        self.self_attn_layer_norm = nn.LayerNorm(d_model)
        self.self_attn = AudioEncoderAttention(d_model, num_heads)
        self.final_layer_norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, ffn_dim, bias=True)
        self.fc2 = nn.Linear(ffn_dim, d_model, bias=True)

    def forward(
        self, x: torch.Tensor, key_mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
        x = x + self.self_attn(self.self_attn_layer_norm(x), key_mask)
        x = x + self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))
        if key_mask is not None:
            x = x * key_mask.unsqueeze(-1).to(dtype=x.dtype)
        return x


class AudioEncoderWrapper(nn.Module):
    def __init__(
        self,
        audio_cfg: Dict[str, Any],
        tokens_per_chunk: int,
        window_aftercnn: int,
    ):
        super().__init__()
        d_model = int(audio_cfg["d_model"])
        num_heads = int(audio_cfg["encoder_attention_heads"])
        ffn_dim = int(audio_cfg["encoder_ffn_dim"])
        num_layers = int(audio_cfg["encoder_layers"])
        out_dim = int(audio_cfg["output_dim"])
        max_pos = int(
            audio_cfg.get(
                "max_position_embeddings",
                audio_cfg.get("max_source_positions", tokens_per_chunk),
            )
        )

        self.tokens_per_chunk = int(tokens_per_chunk)
        self.window_aftercnn = int(max(1, window_aftercnn))
        self.positional_embedding = SinusoidsPositionEmbedding(
            max(max_pos, self.tokens_per_chunk), d_model
        )
        self.layers = nn.ModuleList(
            [AudioEncoderLayer(d_model, num_heads, ffn_dim) for _ in range(num_layers)]
        )
        self.ln_post = nn.LayerNorm(d_model)
        self.proj1 = nn.Linear(d_model, d_model, bias=True)
        self.proj2 = nn.Linear(d_model, out_dim, bias=True)

    def forward(
        self, hidden_states: torch.Tensor, token_mask: torch.Tensor
    ) -> torch.Tensor:
        b, t, h = hidden_states.shape
        pos_idx = torch.arange(t, device=hidden_states.device) % self.tokens_per_chunk
        pos_emb = F.embedding(pos_idx, self.positional_embedding.positional_embedding)
        x = hidden_states + pos_emb.unsqueeze(0).to(dtype=hidden_states.dtype)
        x = x * token_mask.unsqueeze(-1).to(dtype=x.dtype)

        wb = self.window_aftercnn
        pad_len = (wb - (t % wb)) % wb
        x = F.pad(x, (0, 0, 0, pad_len))
        t_pad = t + pad_len
        nblk = t_pad // wb
        x = x.view(b, nblk, wb, h).contiguous().view(b * nblk, wb, h)

        km = F.pad(token_mask, (0, pad_len), value=False)
        km = km.view(b, nblk, wb).contiguous().view(b * nblk, wb)

        for layer in self.layers:
            x = layer(x, km)

        x = x.view(b, nblk * wb, h)[:, :t]
        x = self.ln_post(x)
        x = self.proj2(F.gelu(self.proj1(x)))
        x = x * token_mask.unsqueeze(-1).to(dtype=x.dtype)
        return x.to(torch.float32)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    cos = cos.to(dtype=x.dtype)
    sin = sin.to(dtype=x.dtype)
    while cos.dim() < x.dim():
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
    return (x * cos) + (_rotate_half(x) * sin)


class Qwen3DecoderLayer(nn.Module):
    def __init__(self, text_cfg: Dict[str, Any]):
        super().__init__()
        hidden = int(text_cfg["hidden_size"])
        inter = int(text_cfg["intermediate_size"])
        num_heads = int(text_cfg["num_attention_heads"])
        num_kv = int(text_cfg["num_key_value_heads"])
        head_dim = int(text_cfg.get("head_dim", hidden // num_heads))
        eps = float(text_cfg.get("rms_norm_eps", 1e-6))
        attn_bias = bool(text_cfg.get("attention_bias", False))

        self.input_layernorm = RMSNorm(hidden, eps=eps)
        self.q_proj = nn.Linear(hidden, num_heads * head_dim, bias=attn_bias)
        self.k_proj = nn.Linear(hidden, num_kv * head_dim, bias=attn_bias)
        self.v_proj = nn.Linear(hidden, num_kv * head_dim, bias=attn_bias)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden, bias=attn_bias)
        self.q_norm = RMSNorm(head_dim, eps=eps)
        self.k_norm = RMSNorm(head_dim, eps=eps)

        self.post_attention_layernorm = RMSNorm(hidden, eps=eps)
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)


class DecoderCoreWrapper(nn.Module):
    def __init__(
        self,
        text_cfg: Dict[str, Any],
        audio_token_id: int,
        max_total_len: int = 512,
    ):
        super().__init__()
        self.audio_token_id = int(audio_token_id)
        self.max_total_len = int(max_total_len)

        vocab_size = int(text_cfg["vocab_size"])
        hidden = int(text_cfg["hidden_size"])
        num_layers = int(text_cfg["num_hidden_layers"])
        self.num_heads = int(text_cfg["num_attention_heads"])
        self.num_kv_heads = int(text_cfg["num_key_value_heads"])
        self.head_dim = int(text_cfg.get("head_dim", hidden // self.num_heads))
        self.group_size = int(self.num_heads // self.num_kv_heads)
        self.qkv_dim = int(self.num_heads * self.head_dim)
        self.scale = float(self.head_dim**-0.5)
        eps = float(text_cfg.get("rms_norm_eps", 1e-6))

        rope_params = text_cfg.get("rope_parameters") or {}
        rope_theta = float(
            rope_params.get("rope_theta", text_cfg.get("rope_theta", 1000000.0))
        )
        half = self.head_dim // 2
        inv_freq = 1.0 / (
            rope_theta ** (torch.arange(0, half, dtype=torch.float32) / half)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        self.embed_tokens = nn.Embedding(vocab_size, hidden)
        self.layers = nn.ModuleList(
            [Qwen3DecoderLayer(text_cfg) for _ in range(num_layers)]
        )
        self.norm = RMSNorm(hidden, eps=eps)
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)

    def _cos_sin(
        self, position_ids_1d: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        freqs = torch.einsum(
            "s,d->sd", position_ids_1d.to(torch.float32), self.inv_freq
        )
        emb = torch.cat([freqs, freqs], dim=-1)
        return torch.cos(emb), torch.sin(emb)

    def _inject_audio_features(
        self,
        tok: torch.Tensor,
        input_ids: torch.Tensor,
        audio_features: torch.Tensor,
    ) -> torch.Tensor:
        b, s, h = tok.shape
        mask = input_ids == self.audio_token_id
        rank = torch.cumsum(mask.to(torch.int64), dim=1) - 1
        a_len = onnx_ops.shape_as_tensor(audio_features)[1].to(torch.int64)
        a_max = torch.clamp(a_len - 1, min=0)
        rank_clamped = torch.minimum(torch.maximum(rank, torch.zeros_like(rank)), a_max)
        idx = rank_clamped.unsqueeze(-1).expand(b, s, h)
        gathered = torch.gather(audio_features, dim=1, index=idx)
        return torch.where(mask.unsqueeze(-1), gathered.to(tok.dtype), tok)

    def _attn_layer(
        self,
        layer: Qwen3DecoderLayer,
        x: torch.Tensor,
        attention_mask: torch.Tensor,
        cache_position: torch.Tensor,
        cache_k_full: torch.Tensor,
        cache_v_full: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = x + (attention_mask.to(dtype=torch.float32).sum() * 0.0).to(dtype=x.dtype)

        x_shape = onnx_ops.shape_as_tensor(x)
        b = x_shape[0]
        s = x_shape[1]
        i64 = x_shape.dtype
        dev = x.device

        cache_capacity = onnx_ops.shape_as_tensor(cache_k_full)[1].to(
            cache_position.dtype
        )
        cp = cache_position.reshape(-1)
        past_len = cp[0]
        past_len_clamped = torch.minimum(past_len, cache_capacity)
        past_len_cache = torch.clamp(past_len_clamped, min=1)

        cache_k = cache_k_full[:, :past_len_cache]
        cache_v = cache_v_full[:, :past_len_cache]

        t_nh = torch.tensor(self.num_heads, device=dev, dtype=i64)
        t_kv = torch.tensor(self.num_kv_heads, device=dev, dtype=i64)
        t_hd = torch.tensor(self.head_dim, device=dev, dtype=i64)

        q = onnx_ops.reshape_from_tensor_shape(
            layer.q_proj(x), torch.stack([b, s, t_nh, t_hd])
        ).permute(0, 2, 1, 3)
        k_kv = onnx_ops.reshape_from_tensor_shape(
            layer.k_proj(x), torch.stack([b, s, t_kv, t_hd])
        ).permute(0, 2, 1, 3)
        v_kv = onnx_ops.reshape_from_tensor_shape(
            layer.v_proj(x), torch.stack([b, s, t_kv, t_hd])
        ).permute(0, 2, 1, 3)

        q = _apply_rope(layer.q_norm(q), cos, sin)
        k_kv = _apply_rope(layer.k_norm(k_kv), cos, sin)

        k_h = k_kv.repeat_interleave(self.group_size, dim=1)
        v_h = v_kv.repeat_interleave(self.group_size, dim=1)

        cache_k_h = cache_k.permute(0, 2, 1, 3).repeat_interleave(
            self.group_size, dim=1
        )
        cache_v_h = cache_v.permute(0, 2, 1, 3).repeat_interleave(
            self.group_size, dim=1
        )

        scores_cache = (
            torch.matmul(q.float(), cache_k_h.float().transpose(-1, -2)) * self.scale
        )
        scores_new = torch.matmul(q.float(), k_h.float().transpose(-1, -2)) * self.scale

        cache_valid = (past_len_clamped > 0).to(dtype=scores_cache.dtype)
        scores_cache = scores_cache + (1.0 - cache_valid) * (-1e4)

        causal_ok = cp.unsqueeze(0) <= cp.unsqueeze(1)
        causal_new = (
            torch.where(
                causal_ok,
                torch.zeros((), device=dev, dtype=scores_new.dtype),
                torch.full((), -1e4, device=dev, dtype=scores_new.dtype),
            )
            .unsqueeze(0)
            .unsqueeze(0)
        )
        scores_new = scores_new + causal_new.expand_as(scores_new)

        scores = torch.cat([scores_cache, scores_new], dim=-1)
        attn = torch.softmax(scores, dim=-1).to(dtype=q.dtype)
        v_total = torch.cat([cache_v_h, v_h], dim=2)
        out = torch.matmul(attn, v_total).permute(0, 2, 1, 3)

        t_qkv = torch.tensor(self.qkv_dim, device=dev, dtype=i64)
        out = onnx_ops.reshape_from_tensor_shape(out, torch.stack([b, s, t_qkv]))
        out = layer.o_proj(out)

        k_delta = k_kv.permute(0, 2, 1, 3).contiguous()
        v_delta = v_kv.permute(0, 2, 1, 3).contiguous()
        return out, k_delta, v_delta

    def forward(
        self,
        input_ids: torch.Tensor,
        audio_features: torch.Tensor,
        attention_mask: torch.Tensor,
        cache_position: torch.Tensor,
        *cache_flat: torch.Tensor,
    ):
        cos, sin = self._cos_sin(cache_position)
        x = self.embed_tokens(input_ids).float()
        x = self._inject_audio_features(x, input_ids, audio_features.float())

        deltas = []
        for i, layer in enumerate(self.layers):
            attn_out, k_delta, v_delta = self._attn_layer(
                layer,
                layer.input_layernorm(x),
                attention_mask,
                cache_position,
                cache_flat[2 * i].float(),
                cache_flat[2 * i + 1].float(),
                cos,
                sin,
            )
            x = x + attn_out
            h = layer.post_attention_layernorm(x)
            x = x + layer.down_proj(F.silu(layer.gate_proj(h)) * layer.up_proj(h))
            deltas.append(k_delta.float())
            deltas.append(v_delta.float())

        logits = self.lm_head(self.norm(x)).float()
        return (logits, *deltas)


def load_weights_into_modules(
    state_dict: Dict[str, torch.Tensor],
    conv_frontend: ConvFrontend,
    encoder: AudioEncoderWrapper,
    decoder: DecoderCoreWrapper,
    tie_word_embeddings: bool,
) -> None:
    def pop_prefix(src: Dict[str, torch.Tensor], prefixes: Tuple[str, ...]):
        for p in prefixes:
            if any(k.startswith(p) for k in src):
                return p
        return ""

    audio_pfx = pop_prefix(
        state_dict, ("model.audio_tower.", "thinker.audio_tower.", "audio_tower.")
    )
    proj_pfx = pop_prefix(
        state_dict,
        ("model.multi_modal_projector.", "thinker.multi_modal_projector."),
    )
    lm_pfx = pop_prefix(
        state_dict, ("model.language_model.", "thinker.model.", "language_model.")
    )

    conv_sd = {}
    for k in (
        "conv2d1.weight",
        "conv2d1.bias",
        "conv2d2.weight",
        "conv2d2.bias",
        "conv2d3.weight",
        "conv2d3.bias",
        "conv_out.weight",
    ):
        conv_sd[k] = state_dict[audio_pfx + k].float()
    conv_frontend.load_state_dict(conv_sd, strict=True)

    enc_sd = {}
    n_audio = len(audio_pfx)
    for k, v in state_dict.items():
        if k.startswith(audio_pfx + "layers.") or k.startswith(audio_pfx + "ln_post."):
            enc_sd[k[n_audio:]] = v.float()
    if proj_pfx:
        enc_sd["proj1.weight"] = state_dict[proj_pfx + "linear_1.weight"].float()
        enc_sd["proj1.bias"] = state_dict[proj_pfx + "linear_1.bias"].float()
        enc_sd["proj2.weight"] = state_dict[proj_pfx + "linear_2.weight"].float()
        enc_sd["proj2.bias"] = state_dict[proj_pfx + "linear_2.bias"].float()
    else:
        for k in ("proj1.weight", "proj1.bias", "proj2.weight", "proj2.bias"):
            enc_sd[k] = state_dict[audio_pfx + k].float()
    encoder.load_state_dict(enc_sd, strict=True)

    dec_sd = {
        "embed_tokens.weight": state_dict[lm_pfx + "embed_tokens.weight"].float(),
        "norm.weight": state_dict[lm_pfx + "norm.weight"].float(),
    }
    n_lm = len(lm_pfx)
    for k, v in state_dict.items():
        if not k.startswith(lm_pfx + "layers."):
            continue
        rest = k[n_lm:]
        rest = rest.replace(".self_attn.", ".").replace(".mlp.", ".")
        dec_sd[rest] = v.float()

    lm_head_key = None
    for cand in ("lm_head.weight", "thinker.lm_head.weight", lm_pfx + "lm_head.weight"):
        if cand in state_dict:
            lm_head_key = cand
            break
    if lm_head_key is not None:
        dec_sd["lm_head.weight"] = state_dict[lm_head_key].float()
    elif tie_word_embeddings:
        dec_sd["lm_head.weight"] = dec_sd["embed_tokens.weight"].clone()
    else:
        raise KeyError("lm_head.weight not found and tie_word_embeddings is False")

    decoder.load_state_dict(dec_sd, strict=True)


REDUCE_OPS = {
    "ReduceMean",
    "ReduceSum",
    "ReduceMax",
    "ReduceMin",
    "ReduceProd",
    "ReduceL1",
    "ReduceL2",
    "ReduceLogSum",
    "ReduceLogSumExp",
    "ReduceSumSquare",
}


REQUIRED_TOKENIZER_FILES = ("vocab.json",)
OPTIONAL_TOKENIZER_FILES = (
    "merges.txt",
    "tokenizer_config.json",
    "tokenizer.json",
    "added_tokens.json",
    "special_tokens_map.json",
    "config.json",
    "generation_config.json",
)


def _reduce_axes_is_attr(op_type: str, opset: int) -> bool:
    if op_type == "ReduceSum":
        return opset < 13
    return opset < 18


def patch_onnx(path_in: str, path_out: str, opset: int = 17, ir: int = 9) -> None:
    m = onnx.load_model(path_in, load_external_data=True)
    inits = {it.name: it for it in m.graph.initializer}
    for node in m.graph.node:
        if (
            node.op_type in REDUCE_OPS
            and len(node.input) == 2
            and _reduce_axes_is_attr(node.op_type, opset)
        ):
            axes_name = node.input[1]
            if axes_name in inits:
                axes = [
                    int(x) for x in numpy_helper.to_array(inits[axes_name]).reshape(-1)
                ]
                node.input.pop(1)
                keep = [a for a in node.attribute if a.name != "axes"]
                del node.attribute[:]
                node.attribute.extend(keep)
                node.attribute.append(helper.make_attribute("axes", axes))
        if node.op_type == "Split":
            if opset < 18:
                keep = [a for a in node.attribute if a.name != "num_outputs"]
                del node.attribute[:]
                node.attribute.extend(keep)
            if len(node.output) == 1:
                inp0, out0 = node.input[0], node.output[0]
                node.op_type = "Identity"
                del node.input[:]
                node.input.append(inp0)
                del node.output[:]
                node.output.append(out0)
                del node.attribute[:]

    if not m.graph.name:
        m.graph.name = "graph_0"
    del m.opset_import[:]
    m.opset_import.append(helper.make_operatorsetid("", int(opset)))
    m.ir_version = int(ir)

    proto_limit = (1 << 31) - 1
    byte_size = m.ByteSize()
    if byte_size >= proto_limit:
        raise ValueError(
            f"{path_out} serialized size ({byte_size} bytes) exceeds the 2 GiB "
            "single-file ONNX protobuf limit"
        )

    target = path_out + ".tmp.onnx"
    try:
        onnx.save_model(m, target, save_as_external_data=False)
        onnx.checker.check_model(target)
        os.replace(target, path_out)
    except Exception:
        if os.path.exists(target):
            os.remove(target)
        raise


def quantize_int8(src: str, dst: str, symmetric: bool, opset: int = 17) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        model_input=src,
        model_output=dst,
        op_types_to_quantize=["MatMul", "Gemm", "Gather"],
        weight_type=QuantType.QInt8 if symmetric else QuantType.QUInt8,
        per_channel=True,
        reduce_range=False,
        extra_options={
            "WeightSymmetric": symmetric,
            "PerChannel": True,
        },
    )
    patch_onnx(dst, dst, opset=opset, ir=9)


def verify_ort(
    model_path: str, feed: Dict[str, np.ndarray], fetches: List[str]
) -> List[np.ndarray]:
    import onnxruntime as ort

    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    outs = sess.run(fetches, feed)
    for out in outs:
        if isinstance(out, np.ndarray) and out.dtype.kind == "f":
            if not np.isfinite(out).all():
                raise RuntimeError(f"Non-finite output in {model_path}")
    return outs


def validate_tokenizer_files(src_dir: Path) -> None:
    missing = [
        name for name in REQUIRED_TOKENIZER_FILES if not (src_dir / name).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing required tokenizer file(s) in {src_dir}: {', '.join(missing)}"
        )


def copy_tokenizer_files(src_dir: Path, dst_dir: Path) -> None:
    validate_tokenizer_files(src_dir)
    tok_dir = dst_dir / "tokenizer"
    tok_dir.mkdir(parents=True, exist_ok=True)
    for name in REQUIRED_TOKENIZER_FILES:
        shutil.copy2(src_dir / name, tok_dir / name)
    for name in OPTIONAL_TOKENIZER_FILES:
        src = src_dir / name
        if src.is_file():
            shutil.copy2(src, tok_dir / name)


def get_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Local directory containing config.json and model.safetensors",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for ONNX models and tokenizer",
    )
    p.add_argument("--max-total-len", type=int, default=512)
    p.add_argument(
        "--chunk-size",
        type=int,
        default=100,
        help="Conv frontend mel chunk size (must be 100 for sherpa-onnx)",
    )
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--no-int8", action="store_true")
    p.add_argument("--verify", action="store_true")
    return p.parse_args()


def main():
    args = get_args()
    if args.chunk_size != 100:
        raise ValueError(
            f"Unsupported --chunk-size={args.chunk_size}; "
            "sherpa-onnx Qwen3-ASR recognizer requires chunk_size=100"
        )
    if args.max_total_len <= 0:
        raise ValueError(f"--max-total-len must be positive, got {args.max_total_len}")
    validate_tokenizer_files(args.model_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.model_dir / "config.json", encoding="utf-8") as f:
        cfg = json.load(f)

    audio_cfg = cfg["audio_config"]
    text_cfg = cfg["text_config"]
    audio_token_id = int(cfg["audio_token_id"])
    tie_emb = bool(
        cfg.get("tie_word_embeddings", text_cfg.get("tie_word_embeddings", True))
    )

    conv_frontend = ConvFrontend(audio_cfg, chunk_size=args.chunk_size).eval()
    encoder = AudioEncoderWrapper(
        audio_cfg,
        tokens_per_chunk=conv_frontend.tokens_per_chunk,
        window_aftercnn=conv_frontend.window_aftercnn,
    ).eval()
    decoder = DecoderCoreWrapper(
        text_cfg,
        audio_token_id=audio_token_id,
        max_total_len=args.max_total_len,
    ).eval()

    safetensors_files = sorted(args.model_dir.glob("model*.safetensors"))
    if not safetensors_files:
        raise FileNotFoundError(f"No model*.safetensors found in {args.model_dir}")
    state_dict: Dict[str, torch.Tensor] = {}
    for sf in safetensors_files:
        state_dict.update(load_file(str(sf), device="cpu"))

    load_weights_into_modules(
        state_dict, conv_frontend, encoder, decoder, tie_word_embeddings=tie_emb
    )
    del state_dict

    # 1. Export conv_frontend.onnx
    conv_path = str(args.out_dir / "conv_frontend.onnx")
    dummy_mel = torch.randn(1, 200, int(audio_cfg["num_mel_bins"]), dtype=torch.float32)
    with torch.no_grad():
        conv_out_pt = conv_frontend(dummy_mel)
        torch.onnx.export(
            conv_frontend,
            (dummy_mel,),
            conv_path,
            input_names=["input_features"],
            output_names=["conv_output"],
            opset_version=args.opset,
            dynamic_axes={
                "input_features": {0: "batch", 1: "n_frames"},
                "conv_output": {0: "batch", 1: "n_audio_tokens"},
            },
            do_constant_folding=True,
            dynamo=False,
        )
    patch_onnx(conv_path, conv_path, opset=args.opset)
    print(f"[export] {conv_path}")

    # 2. Export encoder.onnx
    enc_raw = str(args.out_dir / "_encoder_raw.onnx")
    enc_path = str(args.out_dir / "encoder.onnx")
    num_tokens = int(conv_out_pt.shape[1])
    token_mask = torch.ones((1, num_tokens), dtype=torch.bool)
    with torch.no_grad():
        audio_feat_pt = encoder(conv_out_pt, token_mask)
        torch.onnx.export(
            encoder,
            (conv_out_pt, token_mask),
            enc_raw,
            input_names=["input_features", "feature_attention_mask"],
            output_names=["audio_features"],
            opset_version=args.opset,
            dynamic_axes={
                "input_features": {0: "batch", 1: "n_audio_tokens"},
                "feature_attention_mask": {0: "batch", 1: "n_audio_tokens"},
                "audio_features": {0: "batch", 1: "n_audio_tokens"},
            },
            do_constant_folding=True,
            dynamo=False,
        )
    patch_onnx(enc_raw, enc_path, opset=args.opset)
    os.remove(enc_raw)
    print(f"[export] {enc_path}")

    # 3. Export decoder.onnx
    dec_raw = str(args.out_dir / "_decoder_raw.onnx")
    dec_path = str(args.out_dir / "decoder.onnx")
    num_layers = len(decoder.layers)
    input_ids = torch.tensor([[audio_token_id] * 4], dtype=torch.int64)
    attention_mask = torch.ones((1, 4), dtype=torch.int64)
    cache_position = torch.arange(4, dtype=torch.int64)
    caches = [
        torch.zeros(
            (1, args.max_total_len, decoder.num_kv_heads, decoder.head_dim),
            dtype=torch.float32,
        )
        for _ in range(2 * num_layers)
    ]

    dec_in_names = [
        "input_ids",
        "audio_features",
        "attention_mask",
        "cache_position",
    ] + [
        f"cache_key_{i}" if j == 0 else f"cache_value_{i}"
        for i in range(num_layers)
        for j in range(2)
    ]
    dec_out_names = ["logits"] + [
        f"key_delta_{i}" if j == 0 else f"value_delta_{i}"
        for i in range(num_layers)
        for j in range(2)
    ]
    dec_dyn = {
        "input_ids": {0: "batch", 1: "seq"},
        "audio_features": {0: "batch", 1: "n_audio_tokens"},
        "attention_mask": {0: "batch", 1: "seq"},
        "cache_position": {0: "seq"},
        "logits": {0: "batch", 1: "seq"},
    }
    for i in range(num_layers):
        dec_dyn[f"cache_key_{i}"] = {0: "batch"}
        dec_dyn[f"cache_value_{i}"] = {0: "batch"}
        dec_dyn[f"key_delta_{i}"] = {0: "batch", 1: "seq"}
        dec_dyn[f"value_delta_{i}"] = {0: "batch", 1: "seq"}

    with torch.no_grad():
        dec_out_pt = decoder(
            input_ids, audio_feat_pt, attention_mask, cache_position, *caches
        )
        torch.onnx.export(
            decoder,
            (input_ids, audio_feat_pt, attention_mask, cache_position, *caches),
            dec_raw,
            input_names=dec_in_names,
            output_names=dec_out_names,
            opset_version=args.opset,
            dynamic_axes=dec_dyn,
            do_constant_folding=True,
            dynamo=False,
        )
    patch_onnx(dec_raw, dec_path, opset=args.opset)
    os.remove(dec_raw)
    print(f"[export] {dec_path}")

    copy_tokenizer_files(args.model_dir, args.out_dir)

    if not args.no_int8:
        enc_i8 = str(args.out_dir / "encoder.int8.onnx")
        dec_i8 = str(args.out_dir / "decoder.int8.onnx")
        quantize_int8(enc_path, enc_i8, symmetric=True, opset=args.opset)
        print(f"[int8]   {enc_i8}")
        quantize_int8(dec_path, dec_i8, symmetric=True, opset=args.opset)
        print(f"[int8]   {dec_i8}")

    if args.verify:
        (conv_ort,) = verify_ort(
            conv_path, {"input_features": dummy_mel.numpy()}, ["conv_output"]
        )
        conv_diff = float(np.max(np.abs(conv_ort - conv_out_pt.numpy())))
        print(f"[verify] conv_frontend max_diff={conv_diff:.6f}")
        if conv_diff > 1e-3:
            raise RuntimeError(
                f"conv_frontend parity check failed: max_diff={conv_diff:.6f} > 1e-3"
            )

        (enc_ort,) = verify_ort(
            enc_path,
            {
                "input_features": conv_ort,
                "feature_attention_mask": token_mask.numpy(),
            },
            ["audio_features"],
        )
        enc_diff = float(np.max(np.abs(enc_ort - audio_feat_pt.numpy())))
        print(f"[verify] encoder       max_diff={enc_diff:.6f}")
        if enc_diff > 1e-3:
            raise RuntimeError(
                f"encoder parity check failed: max_diff={enc_diff:.6f} > 1e-3"
            )

        dec_feed = {
            "input_ids": input_ids.numpy(),
            "audio_features": enc_ort,
            "attention_mask": attention_mask.numpy(),
            "cache_position": cache_position.numpy(),
        }
        for i in range(num_layers):
            dec_feed[f"cache_key_{i}"] = caches[2 * i].numpy()
            dec_feed[f"cache_value_{i}"] = caches[2 * i + 1].numpy()
        (dec_ort,) = verify_ort(dec_path, dec_feed, ["logits"])
        dec_pt = dec_out_pt[0].numpy()
        dec_diff = float(np.max(np.abs(dec_ort - dec_pt)))
        print(f"[verify] decoder       max_diff={dec_diff:.6f}")
        if dec_diff > 1e-2:
            raise RuntimeError(
                f"decoder parity check failed: max_diff={dec_diff:.6f} > 1e-2"
            )
        if not np.array_equal(dec_ort.argmax(axis=-1), dec_pt.argmax(axis=-1)):
            raise RuntimeError("decoder parity check failed: argmax token mismatch")

        if not args.no_int8:
            verify_ort(
                str(args.out_dir / "encoder.int8.onnx"),
                {
                    "input_features": conv_ort,
                    "feature_attention_mask": token_mask.numpy(),
                },
                ["audio_features"],
            )
            verify_ort(str(args.out_dir / "decoder.int8.onnx"), dec_feed, ["logits"])
            print("[verify] int8 encoder + decoder ok")


if __name__ == "__main__":
    main()
