---
license: cc-by-4.0
language:
- multilingual
pipeline_tag: automatic-speech-recognition
tags:
- phone-recognition
- ipa
---

# Introduction

This directory includes the ZIPA small CTC model (`zipa-small-crctc-500k`)
from <https://github.com/lingjzhu/zipa>.

ZIPA is a phone recognizer. It outputs IPA symbols (127 tokens) for speech in
many languages.

The model files come from
<https://huggingface.co/anyspeech/zipa-small-crctc-500k> (revision
dfe87c97662606fa6db90ad06f627d4363314744). Meta data was added with
<https://github.com/k2-fsa/sherpa-onnx/tree/master/scripts/zipa>, which
changes no output. Its output frames are 20 ms long, so the meta data sets
`subsampling_factor=2`. sherpa-onnx versions later than 2.0.3 read it; older
versions give timestamps that are twice the true time.

The model is licensed under CC BY 4.0. If you use it, please credit
"ZIPA: A family of efficient models for multilingual phone recognition"
by Zhu et al.

`test_wavs/` contains three test waves from the `asr-models` release of
sherpa-onnx: English, Mandarin and German.

# Usage

Run this in the directory of the extracted package. Replace
`/path/to/sherpa-onnx-offline` with the binary from a sherpa-onnx build
(`build/bin/`) or from a sherpa-onnx release archive (`bin/`).

```bash
/path/to/sherpa-onnx-offline \
  --zipformer-ctc-model=./model.onnx \
  --tokens=./tokens.txt \
  ./test_wavs/en.wav
```

In the int8 package, the model file is `model.int8.onnx`.
