# Introduction

See also https://github.com/KittenML/KittenTTS

## KittenTTS v0.8

Use `v0_8/run.sh` to prepare a sherpa-onnx compatible model directory from
the upstream Hugging Face assets:

```bash
cd scripts/kitten-tts/v0_8
python3 -m pip install numpy onnx
./run.sh KittenML/kitten-tts-nano-0.8-fp32
./run.sh KittenML/kitten-tts-nano-0.8-int8
./run.sh KittenML/kitten-tts-micro-0.8
./run.sh KittenML/kitten-tts-mini-0.8
```

The generated `voices.bin` preserves all v0.8 reference rows. The ONNX metadata
marks v0.8 models with `version=8`, `end_id=10`, `add_pad_after_end=1`, and
`max_token_len=400` so the runtime selects the same style row as upstream.
Use package directories like `kitten-mini-en-v0_8`,
`kitten-micro-en-v0_8`, `kitten-nano-en-v0_8-fp32`, or
`kitten-nano-en-v0_8-int8`.

## Kitten TTS 2 Mini

From the repository root, run the same export used by CI:

```bash
python3 -m pip install numpy 'onnxruntime>=1.20'
./scripts/kitten-tts/v2_mini/run.sh
```

The script downloads a pinned upstream revision, tests both graphs on CPU,
and creates `kitten-mini-v2-int8.tar.bz2` and `kitten-mini-v2-int4.tar.bz2`
in the working directory. The `export-kitten-v2-mini-to-onnx` workflow
uploads those archives to the `tts-models` GitHub release and publishes the
unpacked contents to the corresponding pre-created model repositories
under `csukuangfj2` on Hugging Face.

To export from a local snapshot instead, download `config.json`, `vocab.json`,
the `voices_*.npz` files, and the desired ONNX graph from
[Kitten TTS 2 Mini](https://huggingface.co/KittenML/kitten-tts-2-mini)
into a local directory. Then run from `scripts/kitten-tts`:

```bash
python3 -m pip install numpy 'onnxruntime>=1.20'
python3 v2_mini/export.py /path/to/snapshot /path/to/new-output --weights int8
python3 v2_mini/test.py /path/to/snapshot -v
```

Use `--weights int4` for the INT4 graph. The test requires both graphs.
Each package keeps one shared `model.onnx` and the upstream token IDs in
`tokens.txt`. `manifest.json` maps each language to a binary file with
little-endian float32 style vectors, stored in speaker order as
`[speaker, token_length, style_component]`. The style row is
`min(len(input_ids) - 1, 509)`, including the start, end, and pad tokens.

These assets target a future Kitten TTS 2 Mini runtime. They cannot be used
with the existing v0.8 runtime. The CPU tests use phoneme input directly;
text normalization and grapheme-to-phoneme conversion are not included.
