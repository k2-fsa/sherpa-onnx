# Voice activity detection with Dart

These examples remove silence from a WAV file using the sherpa-onnx Dart VAD
stream API. They support Silero VAD, TEN VAD, and FireRed VAD. The output WAV
concatenates the detected speech segments.

## Quick start

Run these commands from `dart-api-examples/vad`:

```bash
./run.sh silero
./run.sh ten
./run.sh fire-red
```

Each command installs Dart dependencies, downloads the selected model and
`lei-jun-test.wav` if needed, and writes an output file:

| Model | Command | Output WAV |
|---|---|---|
| Silero VAD | `./run.sh silero` | `lei-jun-test-silero-no-silence.wav` |
| TEN VAD | `./run.sh ten` | `lei-jun-test-ten-no-silence.wav` |
| FireRed VAD | `./run.sh fire-red` | `lei-jun-test-fire-red-no-silence.wav` |

`./run.sh` defaults to Silero VAD. You can also use `./run-ten-vad.sh` and
`./run-fire-red-vad.sh` as shortcuts.

## VAD models and stream API

When running Dart directly, specify exactly one VAD model option:

| Model | Option | Download |
|---|---|---|
| Silero VAD | `--silero-vad` | [silero_vad.onnx](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) |
| TEN VAD | `--ten-vad` | [ten-vad.onnx](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) |
| FireRed VAD | `--fire-red-vad` | [fire_red_vad.onnx](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx) |

For more about FireRed VAD, see its
[model documentation](https://k2-fsa.github.io/sherpa/onnx/vad/firered-vad.html).

The following commands download all three models and run each one on the same
input file. Replace `--input-wav` with your own WAV filename to process another
recording.

```bash
dart pub get

curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx
curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx
curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/lei-jun-test.wav

dart run ./bin/vad.dart \
  --silero-vad ./silero_vad.onnx \
  --input-wav ./lei-jun-test.wav \
  --output-wav ./lei-jun-test-silero-no-silence.wav

dart run ./bin/vad.dart \
  --ten-vad ./ten-vad.onnx \
  --input-wav ./lei-jun-test.wav \
  --output-wav ./lei-jun-test-ten-no-silence.wav

dart run ./bin/vad.dart \
  --fire-red-vad ./fire_red_vad.onnx \
  --input-wav ./lei-jun-test.wav \
  --output-wav ./lei-jun-test-fire-red-no-silence.wav
```

Each audio source uses an `OnlineStream` created by `vad.createStream()`.
The example feeds 0.2-second chunks with the input WAV's actual sample rate,
including the final shorter chunk. The detector reads its sample rate from the
model and resamples input when needed. Output segments and the saved WAV use
`vad.sampleRate`; there is no need to configure the model sample rate or window
size in the example.

After every `vad.process(stream)` call, the example checks speech state and
drains completed segments inside the ready loop. After `vad.flush(stream)`, it
drains again even if `vad.isReady(stream)` is false. It frees the stream before
the detector. Detector-level methods without a stream remain available for
backward compatibility.

## Source files

| File | Purpose |
|---|---|
| [bin/vad.dart](bin/vad.dart) | Reads a WAV, feeds a VAD stream, and saves the detected speech. Supports all three models. |
| [bin/ten-vad.dart](bin/ten-vad.dart) | Alternate entry point using the same implementation. |
| [bin/fire-red-vad.dart](bin/fire-red-vad.dart) | Alternate entry point using the same implementation. |
| [lib/vad_config.dart](lib/vad_config.dart) | Validates the selected model option and constructs the detector. |

For speech recognition of detected segments, see the
[VAD + non-streaming ASR examples](../vad-with-non-streaming-asr/README.md).
