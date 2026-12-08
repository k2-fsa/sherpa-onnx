# GigaAM

## Russian speech models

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

On macOS, run the export from this directory in a fresh Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
./run-rnnt-multilingual-v2.sh
```

The script exports both precisions to `model/fp32` and `model/int8` and tests
each on the same recording with Auto and a Russian language hint.

For a release, run the [GigaAM workflow](../../../.github/workflows/export-nemo-giga-am-to-onnx.yaml)
manually and choose `multilingual-v2`. CI packages each precision separately.
With `publish` disabled, the Multilingual-v2 job saves both archives in Actions.
Enable `publish` on upstream `master` to upload the archives to the GitHub
`asr-models` release and the unpacked models to their respective Hugging Face repositories.
The existing GigaAM job also runs on dispatch in the upstream repository and
uses its original release settings.
