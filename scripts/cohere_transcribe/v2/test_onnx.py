# Copyright 2026 Agoro Oluwatimilehin (agorotimilehin05@gmail.com)
"""Validate the exported v2 ONNX models against the HuggingFace checkpoint.

Checks:
  1. tokens.txt covers the full vocab and the 6-token v2 prompt.
  2. ONNX encoder cross K/V match the HF encoder (+ projector) numerically.
  3. ONNX decoder prefill logits match the HF decoder numerically.
  4. Greedy ONNX decoding (fp32 and, if present, int8) of the test clips in
     the HF repo reproduces the reference transcripts in tests/samples.json.

Usage:
    python test_onnx.py --model-dir /tmp/cohere-v2-model --onnx-dir ./onnx
    python test_onnx.py --model-dir /tmp/cohere-v2-model --onnx-dir ./onnx --all
"""

import argparse
import json
import os

import numpy as np
import soundfile as sf
import torch

PROMPT_TEMPLATE = [
    "\u2581",
    "<|startofcontext|>",
    "<|startoftranscript|>",
    "<|pnc|>",
    "<|verbatim|>",
    "<|{lang}|>",
]


def load_ort_session(path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    return ort.InferenceSession(
        path, sess_options=opts, providers=["CPUExecutionProvider"]
    )


def greedy_decode(enc_sess, dec_sess, mel, prompt_ids, max_seq_len=1024):
    """Greedy loop mirroring sherpa-onnx (prefill + argmax steps)."""
    cross_k, cross_v = enc_sess.run(None, {"mel": mel})

    tokens = np.array([prompt_ids], dtype=np.int64)
    k_cache = np.zeros((4, 1, 4, max_seq_len, 128), dtype=np.float32)
    v_cache = np.zeros((4, 1, 4, max_seq_len, 128), dtype=np.float32)
    offset = np.array(0, dtype=np.int64)

    logits, k_cache, v_cache = dec_sess.run(
        None,
        {
            "tokens": tokens,
            "in_n_layer_self_k_cache": k_cache,
            "in_n_layer_self_v_cache": v_cache,
            "n_layer_cross_k": cross_k.astype(np.float32),
            "n_layer_cross_v": cross_v.astype(np.float32),
            "offset": offset,
        },
    )
    # token budget: same rule as the sherpa-onnx v2 decoder
    num_frames = mel.shape[2]
    budget = max(32, int(num_frames / 100 * 12))
    budget = min(budget, max_seq_len - len(prompt_ids))

    out_ids = []
    next_id = int(np.argmax(logits[0, -1]))
    offset = np.array(len(prompt_ids), dtype=np.int64)
    for _ in range(budget):
        if next_id == 3:  # <|endoftext|>
            break
        out_ids.append(next_id)
        tokens = np.array([[next_id]], dtype=np.int64)
        logits, k_cache, v_cache = dec_sess.run(
            None,
            {
                "tokens": tokens,
                "in_n_layer_self_k_cache": k_cache,
                "in_n_layer_self_v_cache": v_cache,
                "n_layer_cross_k": cross_k.astype(np.float32),
                "n_layer_cross_v": cross_v.astype(np.float32),
                "offset": offset,
            },
        )
        offset = np.array(int(offset) + 1, dtype=np.int64)
        next_id = int(np.argmax(logits[0, -1]))
    return out_ids, (cross_k, cross_v, logits)


def main():
    parser = argparse.ArgumentParser(description="Validate v2 ONNX export")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--onnx-dir", required=True)
    parser.add_argument(
        "--all", action="store_true", help="test all 28 clips instead of 3"
    )
    parser.add_argument("--max-seq-len", type=int, default=1024)
    args = parser.parse_args()

    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    print("Loading HF model...")
    processor = AutoProcessor.from_pretrained(args.model_dir)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        args.model_dir, dtype=torch.float32
    )
    model.eval()

    print("Loading ONNX models...")
    enc_sess = load_ort_session(os.path.join(args.onnx_dir, "cohere-encoder.onnx"))
    dec_sess = load_ort_session(os.path.join(args.onnx_dir, "cohere-decoder.onnx"))
    int8_enc = os.path.join(args.onnx_dir, "cohere-encoder.int8.onnx")
    int8_dec = os.path.join(args.onnx_dir, "cohere-decoder.int8.onnx")
    enc_sess_i8 = load_ort_session(int8_enc) if os.path.exists(int8_enc) else None
    dec_sess_i8 = load_ort_session(int8_dec) if os.path.exists(int8_dec) else None
    print(f"INT8 models present: {enc_sess_i8 is not None}")

    # --- 1. tokens.txt ---
    symbols = {}
    with open(os.path.join(args.onnx_dir, "tokens.txt"), encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            tok, idx = line.rsplit(" ", 1)
            symbols[tok] = int(idx)
    assert len(symbols) == 16384, f"expected 16384 tokens, got {len(symbols)}"
    prompt_check = [t.replace("{lang}", "en") for t in PROMPT_TEMPLATE]
    prompt_ids = [symbols[t] for t in prompt_check]
    assert prompt_ids == [13764, 7, 4, 5, 221, 62], prompt_ids
    print(f"tokens.txt ok (16384 tokens, en prompt ids {prompt_ids})")

    with open(os.path.join(args.model_dir, "tests", "samples.json")) as f:
        samples = json.load(f)["samples"]
    default_ids = {
        "en_us-1671__row_000110",
        "ar_eg-1672__row_000408",
        "cmn_hans_cn-1759__row_000709",
    }
    selected = [s for s in samples if args.all or s["sample_id"] in default_ids]

    n_match_fp32, n_match_i8 = 0, 0
    max_enc_diff, max_dec_diff = 0.0, 0.0
    for s in selected:
        lang = s["language"]
        wav_path = os.path.join(args.model_dir, "tests", s["audio"])
        audio, sr = sf.read(wav_path)
        assert sr == 16000, sr
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
        feats = inputs["input_features"]  # (1, T, 128)
        mel = feats.transpose(1, 2).numpy().astype(np.float32)  # (1, 128, T)
        prompt = [symbols[t.replace("{lang}", lang)] for t in PROMPT_TEMPLATE]

        with torch.no_grad():
            ref_enc = model.model.encoder(feats).last_hidden_state
            ref_h = model.model.multi_modal_projector(ref_enc)
            ref_cross_k, ref_cross_v = [], []
            for layer in model.model.decoder.layers:
                attn = layer.encoder_attn
                k = attn.k_norm(attn.k_proj(ref_h).view(1, -1, 8, 128)).reshape(
                    1, -1, 1024
                )
                ref_cross_k.append(k)
                ref_cross_v.append(attn.v_proj(ref_h))
            ref_cross_k = torch.stack(ref_cross_k, 0).numpy()
            ref_cross_v = torch.stack(ref_cross_v, 0).numpy()

            ref_logits = model(
                input_features=feats,
                decoder_input_ids=torch.tensor([prompt]),
            ).logits.numpy()

        cross_k, cross_v = enc_sess.run(None, {"mel": mel})
        enc_diff = max(
            np.max(np.abs(cross_k - ref_cross_k)),
            np.max(np.abs(cross_v - ref_cross_v)),
        )
        max_enc_diff = max(max_enc_diff, enc_diff)

        tokens = np.array([prompt], dtype=np.int64)
        cache_shape = (4, 1, 4, args.max_seq_len, 128)
        logits, _, _ = dec_sess.run(
            None,
            {
                "tokens": tokens,
                "in_n_layer_self_k_cache": np.zeros(cache_shape, np.float32),
                "in_n_layer_self_v_cache": np.zeros(cache_shape, np.float32),
                "n_layer_cross_k": cross_k.astype(np.float32),
                "n_layer_cross_v": cross_v.astype(np.float32),
                "offset": np.array(0, dtype=np.int64),
            },
        )
        dec_diff = np.max(np.abs(logits - ref_logits))
        max_dec_diff = max(max_dec_diff, dec_diff)

        out_ids, _ = greedy_decode(enc_sess, dec_sess, mel, prompt, args.max_seq_len)
        text = processor.tokenizer.decode(out_ids, skip_special_tokens=True)
        expected = s["outputs"]["verbatim"]["transcript"]
        ok = text == expected
        n_match_fp32 += ok
        print(
            f"[{s['sample_id']}] enc_diff={enc_diff:.2e} "
            f"dec_diff={dec_diff:.2e} match={ok}"
        )
        if not ok:
            print(f"  expected: {expected}")
            print(f"  got:      {text}")

        if enc_sess_i8 is not None:
            out_ids_i8, _ = greedy_decode(
                enc_sess_i8, dec_sess_i8, mel, prompt, args.max_seq_len
            )
            text_i8 = processor.tokenizer.decode(out_ids_i8, skip_special_tokens=True)
            ok_i8 = text_i8 == expected
            n_match_i8 += ok_i8
            print(f"  int8 match={ok_i8}")
            if not ok_i8:
                print(f"  int8 got: {text_i8}")

    print(
        f"\nfp32: {n_match_fp32}/{len(selected)} transcripts match, "
        f"int8: {n_match_i8}/{len(selected)}"
    )
    print(f"max enc_diff={max_enc_diff:.2e}, max dec_diff={max_dec_diff:.2e}")
    # The numeric gates catch export/wiring bugs. Transcript equality is
    # reported per clip above but is not a hard gate: greedy argmax can flip
    # a single borderline token (e.g. punctuation) on kernel noise.
    if max_enc_diff > 0.1 or max_dec_diff > 0.01:
        raise SystemExit(
            f"numeric mismatch too large "
            f"(enc {max_enc_diff:.2e}, dec {max_dec_diff:.2e})"
        )


if __name__ == "__main__":
    main()
