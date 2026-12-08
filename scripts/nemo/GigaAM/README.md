# Introduction

This folder contains scripts for converting models from
https://github.com/salute-developers/GigaAM
to sherpa-onnx.

The ASR models are for Russian speech recognition in this folder.

Please see the license of the models at
https://github.com/salute-developers/GigaAM/blob/main/LICENSE

## GigaAM Multilingual-v2 offline RNN-T

Multilingual-v2 supports English, Russian, and 19 other languages. See the
[model guide](multilingual-v2/README.md) for the 21 supported languages, downloads,
and inference with the offline CLI or ONNX Runtime.

From the root of sherpa-onnx, run the export in a Python 3.12 environment. The
script installs pinned dependencies, verifies the source checkpoint and sample,
and smoke-tests automatic language selection and the Russian preset. Use a
working directory outside the checkout with enough space for the checkpoint
and both exports.

```bash
work=$(mktemp -d)
python3.12 -m venv "$work/.venv"
source "$work/.venv/bin/activate"
scripts/nemo/GigaAM/run-rnnt-multilingual-v2.sh "$work"
name=sherpa-onnx-nemo-transducer-punct-giga-am-multilingual-v2-2026-12-04
scripts/nemo/GigaAM/package-rnnt-multilingual-v2.sh "$work/model" "$work/assets" "$name"
```

The full run writes `model/fp32` and `model/int8`, each with one encoder for
all supported languages. For a quicker local check, pass `--smoke` after the
working directory to export FP32 only. The export requires a new `model`
directory and can reuse checkpoint files in `source` after verifying them.
Each release archive contains one precision and its file checksums.

The [GigaAM export workflow](../../../.github/workflows/export-nemo-giga-am-to-onnx.yaml)
exports both precisions and tests automatic language selection and a Russian
hint on pull requests affecting Multilingual-v2. For a manual build, select
`model: multilingual-v2`. With `publish` disabled, the archives are available
as a workflow artifact. Enable `publish` on upstream `master` to release
the verified archives on GitHub and the unpacked FP32 and INT8 directories
in the `csukuangfj` model repository on Hugging Face.
