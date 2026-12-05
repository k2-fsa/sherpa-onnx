# Introduction

This folder contains scripts for adding meta data to the
[ZIPA](https://github.com/lingjzhu/zipa) small CTC models from
<https://huggingface.co/anyspeech/zipa-small-crctc-500k>.

ZIPA is a phone recognizer. It outputs IPA symbols (127 tokens) for speech in
many languages, which is useful for pronunciation assessment, for aligning
speech in languages without a lexicon, and for phonetic transcription. The
models are licensed under CC BY 4.0.

| Precision | File | Size |
|---|---|---|
| fp32 | `model.onnx` | 260 MB |
| int8 | `model.int8.onnx` | 71 MB |

They already run with `--zipformer-ctc-model`. Their output frames are 20 ms
long, so [./add_meta_data.py](./add_meta_data.py) sets
`subsampling_factor=2` in the meta data. sherpa-onnx reads it since #4358.
With an older sherpa-onnx, or without the key, the timestamps are twice the
true time.

- [./run.sh](./run.sh) downloads the models, runs
  [./add_meta_data.py](./add_meta_data.py), which also checks that the outputs
  do not change, and decodes three test waves with [./test.py](./test.py)
- [./test.py](./test.py) decodes a wave with onnxruntime and the same
  features as sherpa-onnx, and prints the tokens and their timestamps
- [export-zipa-to-onnx.yaml](../../.github/workflows/export-zipa-to-onnx.yaml)
  runs [./run.sh](./run.sh) and publishes one package per model to the
  `asr-models` release, with [./README-package.md](./README-package.md) as
  its `README.md` and the three test waves in `test_wavs/`

```bash
../../build/bin/sherpa-onnx-offline \
  --zipformer-ctc-model=./model.int8.onnx \
  --tokens=./tokens.txt \
  ./en-16k.wav
```

On `en-16k.wav`, `int16-1-channel-zh.wav` and `de.wav`, both models give the
same tokens and timestamps in sherpa-onnx as in `./test.py` with
onnxruntime 1.32. With onnxruntime 1.17.1, the int8 model differs in 3 of
the 88 tokens of `int16-1-channel-zh.wav` (one token fewer, two others
different).
