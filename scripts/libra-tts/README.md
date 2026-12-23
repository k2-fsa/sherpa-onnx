# Libra-TTS ONNX export and Python tests

This folder provides scripts to prepare [Libra-TTS](https://huggingface.co/Ekam/Libra-TTS)
for sherpa-onnx and to run it with the `onnxruntime` Python API.

- Model: [Ekam/Libra-TTS](https://huggingface.co/Ekam/Libra-TTS) (Apache-2.0), a 0.3B
  fine-tune/distill of Qwen3-TTS-12Hz supporting 16 languages and 8 voices at 24 kHz.
- Upstream code: https://github.com/ekambrar100/Libra-TTS

Libra-TTS uses three ONNX graphs, all included in the upstream Hugging Face repo under
`onnx/` and kept side by side in `--output-dir`:

- `talker.onnx`: prompt/frame embeddings and the 14-layer causal LM with an explicit KV
  cache, producing the last hidden state and code-0 logits.
- `predictor.onnx`: 5-layer residual code predictor for codes 1..15 of each frame.
- `decoder.onnx`: codec decoder producing 24 kHz audio from codes, with explicit causal
  state for streaming in chunks of 8 frames.

`export_onnx.py` validates the three ONNX graphs, attaches sherpa-onnx metadata to their
`metadata_props` (graph weights and operators are unchanged), and copies `config.json`,
`tokenizer.json` and `frontend/` into the output folder. C++ runtime support is not part
of this folder; see the Python tests for end-to-end verification.

## Install dependencies

```bash
pip install onnx onnxruntime soundfile "tokenizers>=0.20,<1.0" pytest
```

`tokenizers` 1.x changed its Python API; use a `<1.0` release. Japanese uses
`pyopenjtalk` when installed and otherwise falls back to reading the text as written.

## Prepare the model

From an already downloaded local copy of `Ekam/Libra-TTS`:

```bash
python3 ./export_onnx.py \
  --src-dir /path/to/Libra-TTS \
  --output-dir ./sherpa-onnx-libra-tts
```

Or omit `--src-dir` to download directly from Hugging Face (`--repo-id` defaults to
`Ekam/Libra-TTS`):

```bash
python3 ./export_onnx.py --output-dir ./sherpa-onnx-libra-tts
```

## Run the onnxruntime Python example

```bash
python3 ./test.py --model-dir ./sherpa-onnx-libra-tts --num-threads 2
```

This synthesizes English, Chinese and Spanish examples, prints elapsed time, audio
duration and RTF, and saves WAV files. Pass `--provider cuda` to use
`CUDAExecutionProvider`.

## Run tests

Unit tests for the text front end and sampling run without model files. Model tests
run when `LIBRA_TTS_MODEL_DIR` points to the folder created by `export_onnx.py`:

```bash
LIBRA_TTS_MODEL_DIR=./sherpa-onnx-libra-tts pytest -v test_libra_tts.py
```

In Python, `LibraTts` from `libra_tts_onnx.py` returns a `GeneratedAudio` object
with float32 `samples` and `sample_rate`:

```python
from libra_tts_onnx import LibraTts

tts = LibraTts("./sherpa-onnx-libra-tts", num_threads=4)
audio = tts.generate("Hello from Libra.", voice="nina", lang="en", seed=0)
```
