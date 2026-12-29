---
license: apache-2.0
language:
  - ja
pipeline_tag: automatic-speech-recognition
library_name: sherpa-onnx
base_model: third-intelligence/Haas-ja-v1.5
tags:
  - tdt
  - onnx
  - nemo
  - sherpa-onnx
---

# sherpa-onnx-nemo-haas-ja-v1.5

This package exports [Third Intelligence's Haas-ja-v1.5](https://huggingface.co/third-intelligence/Haas-ja-v1.5) for offline Japanese speech recognition. It contains FP32, INT8, and ternary INT2 encoder packages. The decoder ONNX graph takes a mode ID on every prediction step: `0` selects the default `verbatim` mode and `1` selects `intended`.

The encoder ONNX graph uses external data. Keep its matching `encoder.weights`, `encoder.int8.weights`, or `encoder.int2.weights` file next to the encoder graph.

The decoder mode is selected per stream. By default, the runtime uses `verbatim`. Set the stream option to `intended` before decoding to select intended transcription. For a decoder graph with a `mode` input, any other value logs a warning and falls back to `verbatim`. Older NeMo decoder graphs without a `mode` input ignore this option and keep their existing behavior. Speaker enrollment and buffered streaming are not exported here.

With the C++ API, set the option on the offline stream before calling `Decode()`:

```cpp
auto stream = recognizer.CreateStream();
stream.SetOption("mode", "intended");  // Omit this for verbatim mode.
stream.AcceptWaveform(sample_rate, samples.data(),
                      static_cast<int32_t>(samples.size()));
recognizer.Decode(&stream);
```

The generic per-stream option is also available through the C API and language bindings that expose offline stream options.

## Files

The FP32 package `sherpa-onnx-nemo-haas-ja-v1.5/` contains:

- `encoder.onnx` and its external data file `encoder.weights`
- `decoder.onnx`
- `joiner.onnx`
- `tokens.txt` and `bpe.vocab`
- Japanese test WAV files under `test_wavs/`

The INT8 package `sherpa-onnx-nemo-haas-ja-v1.5-int8/` contains:

- `encoder.int8.onnx` and its external data file `encoder.int8.weights`
- `decoder.int8.onnx`
- `joiner.int8.onnx`
- `tokens.txt` and `bpe.vocab`
- Japanese test WAV files under `test_wavs/`

The ternary INT2 encoder package `sherpa-onnx-nemo-haas-ja-v1.5-int2/` contains:

- `encoder.int2.onnx` and its external data file `encoder.int2.weights`
- `decoder.int8.onnx` and `joiner.int8.onnx`, the same full INT8 graphs as the
  INT8 package
- `tokens.txt` and `bpe.vocab`
- Japanese test WAV files under `test_wavs/`

The ternary and INT8 quantization arithmetic and packing expressions are adapted
from Studio Yebisu's Apache-2.0
[Haas-ja-v1.5-Ternary-4bit packing.py](https://huggingface.co/StudioYebisu-ship-it/Haas-ja-v1.5-Ternary-4bit/blob/main/packing.py).
The ONNX graph conversion is specific to this exporter. The source is the
original Third Intelligence checkpoint, not the reference's ternary model.

The tensor selection follows the reference:

- **Ternary 2-bit:** 264 matrices: four feed-forward, five attention, and two
  pointwise convolution matrices in each of the 24 encoder layers. Groups
  contain 32 weights and codes are `-1`, `0`, or `1`, matching the reference's
  `quantize(w, "ternary", 32)`. Eligible pointwise convolutions become
  transposes and `MatMulNBits` with `bits=2`.
- **INT8:** all weights in the decoder and joiner graphs, plus the encoder's
  `encoder.pre_encode.out.weight` subsampling output projection.
- **FP32:** all other encoder weights, activations, and decoder states. This
  differs from the reference's BF16 storage for most remaining tensors.

Scales are rounded to FP16 as in the reference, then stored as FP32 for the
ONNX operators. The encoder's INT8 projection is rescaled for floating-point
computation. These are weight-storage choices, not a claim that all computation
is integer.

`export_onnx.py` writes `quantization.json`, identifying the selected source
weights by shape and content. `quantize_int2.py` uses it to match the exported
FP32 graph, independently of generated initializer names. Conversion fails
if any of the 264 ternary matrices or the INT8 encoder projection cannot be found.
The manifest is
needed only for export and is not included in the runtime package.

CI prints actual file sizes for the ternary encoder and INT8 decoder and
joiner. This ONNX format stores four ternary codes per byte plus per-group
scales. The reference `packing.py` uses base-3 packing for five ternary codes
per byte in its ternary mode and has different storage for scales and other
tensors, so file sizes and reported accuracy are not directly comparable.

## Test with Python ONNX Runtime

From the sherpa-onnx repository root, run the script from its directory so its relative paths resolve correctly. It downloads the model and WAV files, exports FP32 and INT8 models plus a ternary INT2 encoder package, and invokes the test separately with `--mode verbatim` and `--mode intended`:

```bash
cd scripts/nemo/haas-ja-v1.5
./run.sh
```

To run one WAV manually from that directory, the command below tests FP32 in verbatim mode. Set `--mode intended` to test intended mode. For INT8, use `.int8.onnx` for all three files. For the ternary INT2 encoder package, use `encoder.int2.onnx` with `decoder.int8.onnx` and `joiner.int8.onnx`.

```bash
cd scripts/nemo/haas-ja-v1.5
python3 ./test_onnx.py \
  --encoder ./encoder.onnx \
  --decoder ./decoder.onnx \
  --joiner ./joiner.onnx \
  --tokens ./tokens.txt \
  --wav ./ja2.wav
```

With the C++ command-line tool, use `--mode=intended` to select intended
transcription. Omit `--mode` or pass `--mode=verbatim` for verbatim mode:

```bash
./build/bin/sherpa-onnx-offline \
  --encoder=./sherpa-onnx-nemo-haas-ja-v1.5/encoder.onnx \
  --decoder=./sherpa-onnx-nemo-haas-ja-v1.5/decoder.onnx \
  --joiner=./sherpa-onnx-nemo-haas-ja-v1.5/joiner.onnx \
  --tokens=./sherpa-onnx-nemo-haas-ja-v1.5/tokens.txt \
  --model-type=nemo_transducer \
  --mode=intended \
  ./sherpa-onnx-nemo-haas-ja-v1.5/test_wavs/ja2.wav
```

`run.sh` downloads `ja2.wav` from the [asr-models release](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ja2.wav) and tests FP32, INT8, and the ternary INT2-encoder/INT8-decoder-and-joiner package in both modes.

ONNX Runtime loads each external encoder weights file automatically when it is beside the matching ONNX file.

## Export

The export scripts are [`scripts/nemo/haas-ja-v1.5/`](https://github.com/k2-fsa/sherpa-onnx/tree/master/scripts/nemo/haas-ja-v1.5). GitHub Actions runs the export and ONNX tests in [`.github/workflows/export-nemo-haas-ja-v1.5.yaml`](https://github.com/k2-fsa/sherpa-onnx/blob/master/.github/workflows/export-nemo-haas-ja-v1.5.yaml), and publishes FP32, INT8, and the ternary INT2-encoder/INT8-decoder-and-joiner package to Hugging Face plus the INT8 and ternary INT2 archives to the GitHub `asr-models` release.

The source weights are Haas-ja-v1.5 from Third Intelligence, licensed under [Apache-2.0](https://huggingface.co/third-intelligence/Haas-ja-v1.5). The export scripts are part of sherpa-onnx, also licensed under [Apache-2.0](https://github.com/k2-fsa/sherpa-onnx/blob/master/LICENSE).
