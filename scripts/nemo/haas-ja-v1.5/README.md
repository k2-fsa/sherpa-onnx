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

This package exports [Third Intelligence's Haas-ja-v1.5](https://huggingface.co/third-intelligence/Haas-ja-v1.5) for offline Japanese speech recognition. It contains FP32, INT8, and INT4 packages. The decoder ONNX graph takes a mode ID on every prediction step: `0` selects the default `verbatim` mode and `1` selects `intended`.

The encoder ONNX graph uses external data. Keep its matching `encoder.weights`, `encoder.int8.weights`, or `encoder.int4.weights` file next to the encoder graph.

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

The INT4 encoder package `sherpa-onnx-nemo-haas-ja-v1.5-int4/` contains:

- `encoder.int4.onnx` and its external data file `encoder.int4.weights`
- INT8 `decoder.int8.onnx` and `joiner.int8.onnx`
- `tokens.txt` and `bpe.vocab`
- Japanese test WAV files under `test_wavs/`

The encoder Q4 code and scale fitting follows the method in Studio Yebisu's
[Haas-ja-v1.5-Ternary-4bit](https://huggingface.co/StudioYebisu-ship-it/Haas-ja-v1.5-Ternary-4bit)
project, specifically its `packing.py` implementation. This exporter adapts
that method to ONNX Runtime's `MatMulNBits` format; it does not copy the source
code directly. It quantizes encoder MatMul weights in groups of 64, refines
the scale three times, rounds codes to `[-8, 7]`, and packs two 4-bit codes
per byte. The scales are rounded to FP16 as in the reference method. The
decoder and joiner remain INT8, matching the mixed-precision package layout.

## Test with Python ONNX Runtime

From the sherpa-onnx repository root, run the script from its directory so its relative paths resolve correctly. It downloads the model and WAV files, exports all three precisions, and invokes the test separately with `--mode verbatim` and `--mode intended`:

```bash
cd scripts/nemo/haas-ja-v1.5
./run.sh
```

To run one WAV manually from that directory, the command below tests FP32 in verbatim mode. Set `--mode intended` to test intended mode. For INT8, use `.int8.onnx` for all three files. For the INT4 encoder package, use `encoder.int4.onnx` with `decoder.int8.onnx` and `joiner.int8.onnx`.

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

`run.sh` downloads `ja2.wav` from the [asr-models release](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ja2.wav) and tests FP32, INT8, and the INT4-encoder/INT8-decoder-and-joiner package in both modes.

ONNX Runtime loads each external encoder weights file automatically when it is beside the matching ONNX file.

## Export

The export scripts are [`scripts/nemo/haas-ja-v1.5/`](https://github.com/k2-fsa/sherpa-onnx/tree/master/scripts/nemo/haas-ja-v1.5). GitHub Actions runs the export and ONNX tests in [`.github/workflows/export-nemo-haas-ja-v1.5.yaml`](https://github.com/k2-fsa/sherpa-onnx/blob/master/.github/workflows/export-nemo-haas-ja-v1.5.yaml), and publishes FP32, INT8, and the mixed INT4/INT8 package to Hugging Face plus the INT8 and mixed INT4/INT8 archives to the GitHub `asr-models` release.

The source weights are Haas-ja-v1.5 from Third Intelligence, licensed under [Apache-2.0](https://huggingface.co/third-intelligence/Haas-ja-v1.5). The export scripts are part of sherpa-onnx, also licensed under [Apache-2.0](https://github.com/k2-fsa/sherpa-onnx/blob/master/LICENSE).
