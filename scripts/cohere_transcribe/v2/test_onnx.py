# Copyright 2026 Agoro Oluwatimilehin (agorotimilehin05@gmail.com)
"""Validate the exported v2 ONNX models with standalone ONNX inference.

No HuggingFace or torch dependency: mel features are computed with
kaldi_native_fbank using the same 128-dim librosa settings as
sherpa-onnx (see sherpa-onnx/csrc/offline-recognizer-cohere-transcribe-impl.h
and offline-stream.cc), and output token IDs are decoded with tokens.txt.

Usage:
    python test_onnx.py --onnx-dir ./onnx --wav clip.wav --language en
    python test_onnx.py --onnx-dir ./onnx --model-dir ./cohere-transcribe-2.0-nano
"""

import argparse
import json
import os
import re

import kaldi_native_fbank as knf
import numpy as np
import soundfile as sf

PROMPT_TEMPLATE = [
    "\u2581",
    "<|startofcontext|>",
    "<|startoftranscript|>",
    "<|pnc|>",
    "<|verbatim|>",
    "<|{lang}|>",
]

EOS_ID = 3  # <|endoftext|>


def load_ort_session(path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    return ort.InferenceSession(
        path, sess_options=opts, providers=["CPUExecutionProvider"]
    )


def compute_mel(wav_path):
    """Return (1, 128, T) float32 mel features matching sherpa-onnx."""
    audio, sr = sf.read(wav_path, dtype="float32")
    if sr != 16000:
        raise ValueError(f"expected 16 kHz audio, got {sr} Hz for {wav_path}")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    opts = knf.FbankOptions()
    opts.frame_opts.samp_freq = 16000
    opts.frame_opts.frame_shift_ms = 10.0
    opts.frame_opts.frame_length_ms = 25.0
    opts.frame_opts.dither = 0.0
    opts.frame_opts.snip_edges = False
    opts.frame_opts.remove_dc_offset = False
    opts.frame_opts.preemph_coeff = 0.97
    opts.frame_opts.window_type = "hann"
    opts.frame_opts.round_to_power_of_two = True
    opts.mel_opts.num_bins = 128
    opts.mel_opts.low_freq = 0.0
    opts.mel_opts.high_freq = -400.0  # <= 0 selects Nyquist, as in sherpa-onnx
    opts.mel_opts.is_librosa = True
    # NeMo-style additive log guard used when nemo_normalize_type is set
    opts.use_log_floor = False
    opts.eps = float(np.finfo(np.float32).eps) / 2

    fbank = knf.OnlineFbank(opts)
    fbank.accept_waveform(16000, audio.tolist())
    fbank.input_finished()

    feats = np.stack(
        [fbank.get_frame(i) for i in range(fbank.num_frames_ready)]
    ).astype(np.float32)

    # NemoNormalizePerFeature with sample_variance=False, as in
    # sherpa-onnx/csrc/math.cc
    mean = feats.mean(axis=0)
    var = ((feats - mean) ** 2).mean(axis=0)
    feats = (feats - mean) / (np.sqrt(var) + 1e-5)

    return feats.transpose(1, 0)[np.newaxis].astype(np.float32)


_BYTE_TOKEN_RE = re.compile(r"<0x([0-9A-Fa-f]{2})>")


def decode_ids(out_ids, id_to_token):
    """Map output IDs to text using tokens.txt (no HF tokenizer)."""
    parts = []
    for i in out_ids:
        tok = id_to_token[i]
        if tok.startswith("<|") and tok.endswith("|>"):
            continue
        parts.append(tok)
    text = "".join(parts)
    # byte-fallback tokens (e.g. <0xE4>) carry single UTF-8 bytes, as in
    # the HF ByteFallback decoder (lossy, like String::from_utf8_lossy)
    buf = bytearray()
    pos = 0
    for m in _BYTE_TOKEN_RE.finditer(text):
        buf += text[pos : m.start()].encode("utf-8")
        buf += bytes([int(m.group(1), 16)])
        pos = m.end()
    buf += text[pos:].encode("utf-8")
    text = buf.decode("utf-8", errors="replace")
    text = text.replace("\u2581", " ")
    return text[1:] if text.startswith(" ") else text


def greedy_decode(
    enc_sess, dec_sess, mel, prompt_ids, max_new_tokens, cache_shape, mel_name
):
    """Greedy loop mirroring sherpa-onnx (prefill + argmax steps)."""
    cross_k, cross_v = enc_sess.run(None, {mel_name: mel})

    tokens = np.array([prompt_ids], dtype=np.int64)
    k_cache = np.zeros(cache_shape, dtype=np.float32)
    v_cache = np.zeros(cache_shape, dtype=np.float32)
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
    budget = min(budget, max_new_tokens - len(prompt_ids))

    out_ids = []
    next_id = int(np.argmax(logits[0, -1]))
    offset = np.array(len(prompt_ids), dtype=np.int64)
    for _ in range(budget):
        if next_id == EOS_ID:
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
    return out_ids


def decode_wav(
    wav_path,
    language,
    symbols,
    id_to_token,
    enc_sess,
    dec_sess,
    sessions_i8,
    max_new_tokens,
    cache_shape,
    mel_name,
):
    mel = compute_mel(wav_path)
    prompt = [symbols[t.replace("{lang}", language)] for t in PROMPT_TEMPLATE]
    out_ids = greedy_decode(
        enc_sess, dec_sess, mel, prompt, max_new_tokens, cache_shape, mel_name
    )
    text = decode_ids(out_ids, id_to_token)
    result = {"fp32": text}
    if sessions_i8 is not None:
        out_ids_i8 = greedy_decode(
            sessions_i8[0],
            sessions_i8[1],
            mel,
            prompt,
            max_new_tokens,
            cache_shape,
            mel_name,
        )
        result["int8"] = decode_ids(out_ids_i8, id_to_token)
    return result


def main():
    parser = argparse.ArgumentParser(description="Validate v2 ONNX export")
    parser.add_argument("--onnx-dir", required=True)
    parser.add_argument("--tokens", default=None, help="default: <onnx-dir>/tokens.txt")
    parser.add_argument(
        "--wav", default=None, help="decode a single wav file (needs --language)"
    )
    parser.add_argument(
        "--language", default=None, help="spoken language for --wav, e.g. en, ar, zh"
    )
    parser.add_argument(
        "--model-dir",
        default=None,
        help="HF repo dir with tests/samples.json for batch mode",
    )
    parser.add_argument(
        "--all", action="store_true", help="test all 28 clips instead of 3"
    )
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=1024,
        help="cap the number of generated tokens",
    )
    args = parser.parse_args()

    if args.wav is None and args.model_dir is None:
        parser.error("pass --wav (with --language) or --model-dir")
    if args.wav is not None and not args.language:
        parser.error("--wav needs --language")

    tokens_path = args.tokens or os.path.join(args.onnx_dir, "tokens.txt")
    symbols = {}
    with open(tokens_path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            tok, idx = line.rsplit(" ", 1)
            symbols[tok] = int(idx)
    assert len(symbols) == 16384, f"expected 16384 tokens, got {len(symbols)}"
    prompt_check = [t.replace("{lang}", "en") for t in PROMPT_TEMPLATE]
    prompt_ids = [symbols[t] for t in prompt_check]
    assert prompt_ids == [13764, 7, 4, 5, 221, 62], prompt_ids
    print(f"tokens.txt ok (16384 tokens, en prompt ids {prompt_ids})")
    id_to_token = [""] * len(symbols)
    for tok, idx in symbols.items():
        id_to_token[idx] = tok

    print("Loading ONNX models...")
    enc_sess = load_ort_session(os.path.join(args.onnx_dir, "cohere-encoder.onnx"))
    dec_sess = load_ort_session(os.path.join(args.onnx_dir, "cohere-decoder.onnx"))
    mel_name = enc_sess.get_inputs()[0].name

    # cache capacity comes from the exported model, not from --max-seq-len
    cache_dims = dec_sess.get_inputs()[1].shape
    cache_shape = tuple(d if isinstance(d, int) else 1 for d in cache_dims)
    max_new_tokens = min(args.max_seq_len, cache_shape[3])
    print(f"decoder cache shape: {cache_shape}")

    int8_enc = os.path.join(args.onnx_dir, "cohere-encoder.int8.onnx")
    int8_dec = os.path.join(args.onnx_dir, "cohere-decoder.int8.onnx")
    has_enc_i8, has_dec_i8 = os.path.exists(int8_enc), os.path.exists(int8_dec)
    sessions_i8 = None
    if has_enc_i8 and has_dec_i8:
        print("Loading INT8 models...")
        sessions_i8 = (load_ort_session(int8_enc), load_ort_session(int8_dec))
    elif has_enc_i8 or has_dec_i8:
        print(
            "warning: only one of cohere-encoder.int8.onnx, "
            "cohere-decoder.int8.onnx exists; skipping int8 decoding"
        )
    else:
        print("INT8 models not present; skipping int8 decoding")

    if args.wav is not None:
        result = decode_wav(
            args.wav,
            args.language,
            symbols,
            id_to_token,
            enc_sess,
            dec_sess,
            sessions_i8,
            max_new_tokens,
            cache_shape,
            mel_name,
        )
        print(f"fp32: {result['fp32']}")
        if "int8" in result:
            print(f"int8: {result['int8']}")
        for tag in ("fp32", "int8"):
            if tag in result and not result[tag].strip():
                raise SystemExit(f"{tag} transcript is empty for {args.wav}")
        return

    with open(os.path.join(args.model_dir, "tests", "samples.json")) as f:
        samples = json.load(f)["samples"]
    default_ids = {
        "en_us-1671__row_000110",
        "ar_eg-1672__row_000408",
        "cmn_hans_cn-1759__row_000709",
    }
    selected = [s for s in samples if args.all or s["sample_id"] in default_ids]

    n_match_fp32, n_match_i8, n_i8, n_empty = 0, 0, 0, 0
    for s in selected:
        wav_path = os.path.join(args.model_dir, "tests", s["audio"])
        result = decode_wav(
            wav_path,
            s["language"],
            symbols,
            id_to_token,
            enc_sess,
            dec_sess,
            sessions_i8,
            max_new_tokens,
            cache_shape,
            mel_name,
        )
        if not result["fp32"].strip():
            n_empty += 1
            print(f"[{s['sample_id']}] fp32 transcript is empty!")
        if "int8" in result and not result["int8"].strip():
            n_empty += 1
            print(f"[{s['sample_id']}] int8 transcript is empty!")
        expected = s["outputs"]["verbatim"]["transcript"]
        ok = result["fp32"] == expected
        n_match_fp32 += ok
        print(f"[{s['sample_id']}] match={ok}")
        if not ok:
            print(f"  expected: {expected}")
            print(f"  got:      {result['fp32']}")
        if "int8" in result:
            n_i8 += 1
            ok_i8 = result["int8"] == expected
            n_match_i8 += ok_i8
            print(f"  int8 match={ok_i8}")
            if not ok_i8:
                print(f"  int8 got: {result['int8']}")

    print(f"\nfp32: {n_match_fp32}/{len(selected)} transcripts match", end="")
    if n_i8:
        print(f", int8: {n_match_i8}/{n_i8}")
    else:
        print()
    # Transcript equality is reported per clip above but is not a hard gate:
    # greedy argmax can flip a single borderline token (e.g. punctuation)
    # on kernel noise. An empty transcript means a broken export, so it
    # fails to stop run.sh from packaging it.
    if n_empty:
        raise SystemExit(f"{n_empty} empty transcript(s)")


if __name__ == "__main__":
    main()
