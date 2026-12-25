# GigaAM-v4 streaming RNN-T

Use the FP32 model from the [GigaAM-v4 streaming export](https://github.com/k2-fsa/sherpa-onnx/pull/4366).
Follow the [export instructions](https://github.com/k2-fsa/sherpa-onnx/blob/10e99782a244d1ed4606cf4e9e463ddf6c8b11db/scripts/nemo/GigaAM/v4-streaming/README.md#export)
or unpack the corresponding `sherpa-onnx-streaming-transducer-giga-am-v4-ru-en-640ms-2026-12-04`
archive. Set `model_dir` to the directory containing `streaming.json`.

```sh
# For a local export, from the sherpa-onnx source root:
model_dir="$PWD/scripts/nemo/GigaAM/v4-streaming/model"
(cd "$model_dir" && shasum -a 256 -c SHA256SUMS)
```

The CPU recognizer keeps acoustic and predictor state in each stream.
Keep `v4_rnnt_640ms_stream_frontend.onnx` beside the encoder. On Android and
HarmonyOS, copy assets to the filesystem first. The greedy decoder ignores
per-stream hotwords.

Build sherpa-onnx with `gigaam_v4` support. For Python, run
`python -m pip install .` from the source root.

## Python streaming API

Run this example from the model directory with a 16 kHz mono PCM16 WAV named
`speech.wav`. Supply normalized float samples to `accept_waveform`.

```python
import sys
import wave
from array import array

import sherpa_onnx

recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
    tokens="tokens.e2e.txt",
    encoder="v4_rnnt_640ms_stream_step.onnx",
    decoder="v4_rnnt_640ms_e2e_decoder.onnx",
    joiner="v4_rnnt_640ms_e2e_joint.onnx",
    model_type="gigaam_v4",
    provider="cpu",
    num_threads=3,
    enable_endpoint_detection=False,
)
stream = recognizer.create_stream()


def drain():
    while recognizer.is_ready(stream):
        recognizer.decode_stream(stream)


with wave.open("speech.wav", "rb") as wav:
    if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
        raise ValueError("Expected 16 kHz mono PCM16 WAV")
    while block := wav.readframes(10240):
        pcm = array("h", block)
        if sys.byteorder == "big":
            pcm.byteswap()
        stream.accept_waveform(16000, [sample / 32768.0 for sample in pcm])
        drain()
        text = recognizer.get_result(stream)
        if text:
            print("partial", text)

stream.input_finished()
drain()
print("final", recognizer.get_result(stream))
```

`get_result` returns cumulative text for the current utterance.
With endpoint detection enabled, check `is_endpoint(stream)` after each decode.
After a detected endpoint, `recognizer.reset(stream)` clears model state and
keeps queued audio for the next segment. An explicit reset before an endpoint
discards queued audio. After EOF, create a new stream to begin another input.
C and C++ clients use the same lifecycle and set `model_config.model_type` to
`gigaam_v4`.

Use `tokens.e2e.txt` with the E2E decoder and joint for formatted text.
Use `tokens.raw.txt` with the raw decoder and joint for plain text. The
frontend and encoder are shared. Each recognizer runs one head.

The recognizer checks the head names on the published decoder, joint, and token
files and rejects a mixed pair. Provide the matching token file on disk. In-memory token tables
(`tokens_buf`) are rejected because they do not identify their head. Keep a
published head-identifying name on at least one file for raw output.
If no name identifies the head, text uses the E2E formatting convention.

## CLI file smoke test

The CLI submits the WAV as one input. Use the Python example to exercise
incremental packet delivery.

```sh
sherpa-onnx --model-type=gigaam_v4 --provider=cpu --num-threads=3 \
  --left-padding=0 --right-padding=0 \
  --decoding-method=greedy_search --enable-endpoint=false \
  --tokens=tokens.e2e.txt \
  --encoder=v4_rnnt_640ms_stream_step.onnx \
  --decoder=v4_rnnt_640ms_e2e_decoder.onnx \
  --joiner=v4_rnnt_640ms_e2e_joint.onnx speech.wav
```

## Streaming regression test

From the source root, set `model_dir` as above. Configure CMake with
`SHERPA_ONNX_ENABLE_PYTHON=ON` and
`SHERPA_ONNX_ENABLE_TESTS=ON`, build `_sherpa_onnx`, and install NumPy in
the Python environment used by the build.

```sh
mkdir -p sherpa-onnx/python/sherpa_onnx/lib
cp build/lib/_sherpa_onnx*.so sherpa-onnx/python/sherpa_onnx/lib/
curl -fL -o build/gigaam-test.wav \
  https://huggingface.co/spaces/k2-fsa/automatic-speech-recognition/resolve/2408de4949741cb03b444a8edbc3d38acd769927/test_wavs/russian/test.wav
export SHERPA_ONNX_GIGAAM_STREAMING_PACKAGE="$model_dir"
export SHERPA_ONNX_GIGAAM_TEST_WAV="$PWD/build/gigaam-test.wav"
ctest --test-dir build -R '^test_online_gigaam_v4_py$' --output-on-failure
```

The WAV SHA-256 is `d6e768803b3bc3afcb08326677f3bb872c9beeed29af40d3579bcc14e74484f8`.
The test checks partial output, EOF draining, queued speech after an endpoint,
and mixed-head rejection. CTest skips it if the fixture variables are unset.

## Other encoder precisions

For a compatible [quantized package](https://huggingface.co/ai-babai/gigaam-v4-onnx/tree/00936113c4ccdb679da0212ebdef8e52b73aac48/rnnt-streaming-640ms),
use the matching encoder filename in the Python and CLI examples. The runtime
also accepts `_stream_step.int8.onnx`, `_stream_step.int4.onnx` and
`_stream_step.fp16.onnx` with the same tensor interface. To run the regression
test with INT8, set `SHERPA_ONNX_GIGAAM_STREAMING_PACKAGE` to that directory
and `SHERPA_ONNX_GIGAAM_STREAMING_ENCODER=v4_rnnt_640ms_stream_step.int8.onnx`.
