#!/usr/bin/env python3
"""Translate with the INT4 encoder/decoder in onnx-int4 by default.

Use --model-dir onnx to run the float32 models instead.
"""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("onnx-int4"))
    parser.add_argument(
        "--text", default="The meeting will start at nine tomorrow morning."
    )
    parser.add_argument("--source", default="eng_Latn")
    parser.add_argument("--target", default="zho_Hans")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--num-threads", type=int, default=4)
    args = parser.parse_args()
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.num_threads
    start = perf_counter()
    encoder = ort.InferenceSession(
        str(args.model_dir / "encoder.onnx"),
        options,
        providers=["CPUExecutionProvider"],
    )
    decoder = ort.InferenceSession(
        str(args.model_dir / "decoder.onnx"),
        options,
        providers=["CPUExecutionProvider"],
    )
    print(f"Model load time: {perf_counter() - start:.3f} s")
    meta = decoder.get_modelmeta().custom_metadata_map
    capacity = int(meta["cache_capacity"])
    if not 1 <= args.max_new_tokens <= capacity:
        parser.error(
            f"--max-new-tokens must be between 1 and cache capacity {capacity}"
        )
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    tags = [
        tokenizer.convert_tokens_to_ids(f"<src={args.source}>"),
        tokenizer.convert_tokens_to_ids(f"<tgt={args.target}>"),
    ]
    if any(t is None or t == tokenizer.unk_token_id for t in tags):
        parser.error("Unsupported source or target language code")
    text_ids = tokenizer.encode(args.text, add_special_tokens=False)
    ids = np.array(
        [[tokenizer.bos_token_id, *tags, *text_ids, tokenizer.eos_token_id]],
        dtype=np.int64,
    )
    mask = np.ones_like(ids)
    shape = (
        int(meta["num_decoder_layers"]),
        1,
        int(meta["num_key_value_heads"]),
        capacity,
        int(meta["head_dim"]),
    )
    k, v = np.zeros(shape, dtype=np.float32), np.zeros(shape, dtype=np.float32)
    token = np.array([[int(meta["decoder_start_token_id"])]], dtype=np.int64)
    generated = []
    start = perf_counter()
    cross_k, cross_v = encoder.run(None, {"tokens": ids, "attention_mask": mask})
    for offset in range(args.max_new_tokens):
        logits, k, v = decoder.run(
            None,
            {
                "tokens": token,
                "in_n_layer_self_k_cache": k,
                "in_n_layer_self_v_cache": v,
                "n_layer_cross_k": cross_k,
                "n_layer_cross_v": cross_v,
                "attention_mask": mask,
                "offset": np.array([offset], dtype=np.int64),
            },
        )
        next_token = int(logits[0, -1].argmax())
        generated.append(next_token)
        if next_token == tokenizer.eos_token_id:
            break
        token = np.array([[next_token]], dtype=np.int64)
    elapsed = perf_counter() - start
    print(f"Source ({args.source}): {args.text}")
    print(
        f"Target ({args.target}): {tokenizer.decode(generated, skip_special_tokens=True)}"
    )
    print(f"Input: {len(text_ids)} text tokens ({ids.shape[1]} encoder tokens)")
    print(
        f"Generated {len(generated)} tokens in {elapsed:.3f} s "
        f"({len(generated) / elapsed:.2f} tokens/s, including encoder processing)"
    )
    if generated[-1] != tokenizer.eos_token_id:
        print("Output token limit reached without EOS; translation may be incomplete.")


if __name__ == "__main__":
    main()
