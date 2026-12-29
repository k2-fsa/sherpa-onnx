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

This package exports [Third Intelligence's Haas-ja-v1.5](https://huggingface.co/third-intelligence/Haas-ja-v1.5) for offline Japanese speech recognition. It contains an FP32 package and an INT8 package. The decoder ONNX graph takes a mode ID on every prediction step: `0` selects the default `verbatim` mode and `1` selects `intended`.

The encoder ONNX graph uses external data. Keep its matching `encoder.weights` or `encoder.int8.weights` file next to the encoder graph.

The Python ONNX test below runs both transcription modes. The current sherpa-onnx C++ NeMo transducer runtime does not yet pass a mode input to the decoder, so these mode-aware decoder graphs need a matching runtime update before they can be loaded by the C++ API. Speaker enrollment and buffered streaming are not exported here.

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

## Test with Python ONNX Runtime

From the sherpa-onnx repository root, `scripts/nemo/haas-ja-v1.5/run.sh` downloads the model and WAV files, exports both precisions, and invokes the test separately with `--mode verbatim` and `--mode intended`. To run one WAV manually, the command below tests FP32 in verbatim mode. Set `--mode intended` to test intended mode, and change all three model filenames to their `.int8.onnx` variants to test INT8.

```bash
cd scripts/nemo/haas-ja-v1.5
python3 ./test_onnx.py \
  --encoder ./encoder.onnx \
  --decoder ./decoder.onnx \
  --joiner ./joiner.onnx \
  --tokens ./tokens.txt \
  --wav ./ja2.wav
```

`run.sh` downloads `ja2.wav` from the [asr-models release](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ja2.wav) and tests it with both the FP32 and INT8 graphs.

ONNX Runtime loads each external encoder weights file automatically when it is beside the matching ONNX file.

## Export

The export script is [`scripts/nemo/haas-ja-v1.5/`](https://github.com/k2-fsa/sherpa-onnx/tree/master/scripts/nemo/haas-ja-v1.5). GitHub Actions runs the export and ONNX tests in [`.github/workflows/export-nemo-haas-ja-v1.5.yaml`](https://github.com/k2-fsa/sherpa-onnx/blob/master/.github/workflows/export-nemo-haas-ja-v1.5.yaml).

The source weights are Haas-ja-v1.5 from Third Intelligence, licensed under [Apache-2.0](https://huggingface.co/third-intelligence/Haas-ja-v1.5). The export scripts are part of sherpa-onnx, also licensed under [Apache-2.0](https://github.com/k2-fsa/sherpa-onnx/blob/master/LICENSE).
