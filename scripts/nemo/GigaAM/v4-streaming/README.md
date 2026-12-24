---
license: mit
language:
  - en
  - ru
pipeline_tag: automatic-speech-recognition
tags:
  - onnx
  - sherpa-onnx
---

# GigaAM-v4 streaming RNN-T

Transcribe English or Russian speech on CPU with the official GigaAM-v4 RNN-T
streaming model. Its fixed right context is 640 ms. The frontend and encoder
keep state between packets. The raw and formatted (E2E) outputs use separate
predictors, joiners and token tables.

## Export

From this directory, in a Python 3.12 virtual environment:

```bash
revision=e9bbf2e773eedd217c6f0d3b89b9728c41332b7d
python -m pip install torch==2.10.0 torchaudio==2.10.0 \
  numpy==2.5.1 onnx==1.19.1 onnxruntime==1.23.2 sentencepiece==0.2.2 omegaconf==2.3.1 \
  "gigaam @ git+https://github.com/salute-developers/GigaAM.git@$revision"

mkdir -p source
base=https://cdn.chatwm.opensmodel.sberdevices.ru/GigaAM
for file in v4_rnnt.ckpt v4_rnnt_e2e_tokenizer.model v4_rnnt_raw_tokenizer.model; do
  curl -fL "$base/$file" -o "source/$file" || exit 1
done
curl -fL "https://raw.githubusercontent.com/salute-developers/GigaAM/$revision/LICENSE" -o source/LICENSE
curl -fL https://www.apache.org/licenses/LICENSE-2.0.txt -o source/LICENSE-APACHE-2.0
python export-onnx-rnnt.py --source-dir source --output-dir model
```

The exporter checks the checkpoint and tokenizers and writes the FP32 graphs
and their companion files to a new directory (about 966 MB). Keep the files
together when copying the model.

## Try a recording

Use `test-onnx-rnnt.py` from the [Sherpa ONNX streaming example]
with a mono 16 kHz PCM16 WAV. The example below runs from the script directory
against a local export:

```bash
curl -fL https://huggingface.co/csukuangfj/tmp-files/resolve/b05ba5ae1fa5c44882ad099397e8a28034ad6e29/GigaAM/example.wav -o example.wav
python test-onnx-rnnt.py --model-dir model example.wav
```

For inference in a separate Python environment, install `numpy`,
`onnxruntime` and `sentencepiece`. From inside an unpacked release or
Hugging Face model directory, point the script at the current directory:

```bash
python /path/to/test-onnx-rnnt.py --model-dir . /path/to/example.wav
```

The example prints cumulative `partial` text as it changes, followed by
`final` after processing the last incomplete chunk. Add `--head raw` for
plain text. The default `--head e2e` includes capitalization and punctuation.

## Release

Run `export-giga-am-v4-streaming-to-onnx` manually from Actions to get a
`.tar.bz2` artifact. The workflow exports the model on Linux x86-64, verifies
its checksums and decodes the example WAV with both heads. Pull requests
that change the workflow, exporter or inference example run the same checks.
Only manual runs build the archive.
The package includes the GigaAM MIT license, Apache-2.0 license and attribution
notice. The export and inference scripts are available in the Sherpa ONNX
repository.

After verifying the artifact, a maintainer can run the workflow on
`k2-fsa/sherpa-onnx:master` with `publish` enabled. The publish job uses the
same run's verified archive for the `asr-models` release and uploads its
contents to the matching model repository under `csukuangfj` on Hugging Face.
The repository's `HF_TOKEN` must have write access there.

[Sherpa ONNX streaming example]: https://github.com/k2-fsa/sherpa-onnx/tree/master/scripts/nemo/GigaAM/v4-streaming
