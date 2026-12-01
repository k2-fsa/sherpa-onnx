# Introduction

This folder contains scripts for converting models from
https://github.com/salute-developers/GigaAM
to sherpa-onnx.

Please see the license of the models at
https://github.com/salute-developers/GigaAM/blob/main/LICENSE

## GigaAM Multilingual-v2 offline RNN-T

The formatted-text head supports English, Russian, Armenian, Azerbaijani,
Bashkir, Belarusian, Dutch, French, Georgian, German, Italian, Kazakh, Kyrgyz,
Polish, Portuguese, Romanian, Spanish, Tajik, Tatar, Turkmen and Uzbek.
The encoder defaults to automatic language selection.

From the root of sherpa-onnx, install the export dependencies in a Python 3.12
environment and download the pinned checkpoint from the model's
[`rnnt` branch](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2/tree/c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8).

```bash
python -m pip install 'gigaam @ git+https://github.com/salute-developers/GigaAM.git@e9bbf2e773eedd217c6f0d3b89b9728c41332b7d' \
  torch==2.10.0 torchaudio==2.10.0 onnx==1.19.1 onnxruntime==1.23.2 \
  safetensors huggingface_hub
hf download ai-sage/GigaAM-Multilingual-v2 config.json model.safetensors \
  e2e_tokenizer.model raw_tokenizer.model LICENSE \
  --revision c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8 --local-dir checkpoint
cp LICENSE checkpoint/LICENSE-APACHE-2.0
python scripts/nemo/GigaAM/export-onnx-rnnt-multilingual-v2.py \
  --model-dir checkpoint --output-dir model --language en --language ru --language ba --int8
```

The exporter writes an FP32 package and, with `--int8`, a second package with
an INT8 encoder. Each language hint adds a small encoder graph referencing the
same weights within that package. Keep the graph files next to
`encoder.weights.data` when copying a package.

Run the Python example on a 16 kHz mono PCM16 recording containing one
utterance (20 ms to 30 seconds). The commands below use the Russian WAV from
the GigaAM v4 example.

```bash
curl -fL https://huggingface.co/csukuangfj/tmp-files/resolve/b05ba5ae1fa5c44882ad099397e8a28034ad6e29/GigaAM/example.wav -o speech.wav
python scripts/nemo/GigaAM/test-onnx-rnnt-multilingual-v2.py \
  --model-dir model/int8 speech.wav
python scripts/nemo/GigaAM/test-onnx-rnnt-multilingual-v2.py \
  --model-dir model/int8 --language ru speech.wav
```

To run the same recording with the offline CLI:

```bash
d=model/int8
sherpa-onnx-offline --encoder="$d/encoder.onnx" --decoder="$d/decoder.onnx" \
  --joiner="$d/joiner.onnx" --tokens="$d/tokens.txt" speech.wav
```

For a known language, select its exported encoder, e.g. `encoder.ba.onnx` for
Bashkir. Use `encoder.onnx` for Auto. The Python example uses the original
GigaAM feature extraction and greedy decoder settings. The stock NeMo CLI
uses different settings and can produce different transcripts.
