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

Use a mono 16 kHz PCM16 WAV. This recording is also used in the other GigaAM
examples:

```bash
curl -fL https://huggingface.co/csukuangfj/tmp-files/resolve/main/GigaAM/example.wav -o example.wav
python test-onnx-rnnt.py --model-dir model example.wav
```

For inference in a separate Python environment, install `numpy`,
`onnxruntime` and `sentencepiece` and copy the exported directory there.
The example prints cumulative `partial` text as it changes, followed by
`final` after processing the last incomplete chunk. Add `--head raw` for
plain text. The default `--head e2e` includes capitalization and punctuation.
