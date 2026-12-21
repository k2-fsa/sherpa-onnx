# Introduction

This folder contains examples for non-streaming ASR with Dart API.

| File | Description|
|------|------------|
|[./bin/moonshine-async.dart](./bin/moonshine-async.dart)| Load and decode with Moonshine Tiny on native platforms. See [./run-moonshine-async.sh](./run-moonshine-async.sh) |
|[./bin/dolphin-ctc.dart](./bin/dolphin-ctc.dart)| Use a [Dolphin](https://github.com/DataoceanAI/Dolphin) Ctc model for speech recognition. See [./run-dolphin-ctc.sh](./run-dolphin-ctc.sh)|
|[./bin/nemo-ctc.dart](./bin/nemo-ctc.dart)| Use a NeMo Ctc model for speech recognition. See [./run-nemo-ctc.sh](./run-nemo-ctc.sh)|
|[./bin/nemo-transducer.dart](./bin/nemo-transducer.dart)| Use a NeMo transducer model for speech recognition. See [./run-nemo-transducer.sh](./run-nemo-transducer.sh)|
|[./bin/paraformer.dart](./bin/paraformer.dart)|Use a paraformer model for speech recognition. See [./run-paraformer.sh](./run-paraformer.sh)|
|[./bin/telespeech-ctc.dart](./bin/telespeech-ctc.dart)| Use models from [Tele-AI/TeleSpeech-ASR](https://github.com/Tele-AI/TeleSpeech-ASR) for speech recognition. See [./run-telespeech-ctc.sh](./run-telespeech-ctc.sh)|
|[./bin/whisper.dart](./bin/whisper.dart)| Use whisper for speech recognition. See [./run-whisper.sh](./run-whisper.sh)|
|[./bin/zipformer-transducer.dart](./bin/zipformer-transducer.dart)| Use a zipformer transducer for speech recognition. See [./run-zipformer-transducer.sh](./run-zipformer-transducer.sh)|
|[./bin/vad-with-paraformer.dart](./bin/vad-with-paraformer.dart)| Use a [silero-vad](https://github.com/snakers4/silero-vad) with paraformer for speech recognition. See [./run-vad-with-paraformer.sh](./run-vad-with-paraformer.sh)|
|[./bin/sense-voice.dart](./bin/sense-voice.dart)| Use a SenseVoice CTC model for speech recognition. See [./run-sense-voice.sh](./run-sense-voice.sh)|

## Asynchronous offline decoding

From this directory in a repository checkout, run
`./run-moonshine-async.sh` with Flutter's `bin` first on your PATH.
This example uses the Dart bindings in `../../flutter/sherpa_onnx` so it
can run before `decodeAsync` is available on pub.dev.

The example shows how often a main-isolate timer fires
during model loading and decoding. Use a new stream for each utterance.
After feeding the waveform, call `await recognizer.decodeAsync(stream)`,
then read `recognizer.getResult(stream)` as in the synchronous example.

Keep the recognizer and stream in one isolate. Using or freeing either
while decoding throws a `StateError`. Wait for the future to complete
before freeing them, even if you stop waiting for the result in your UI.
On web, `decodeAsync` reports an `UnsupportedError`. The synchronous
`decode` method remains available.

## Paraformer with VAD

The stream-based VAD example requires a native library with VAD stream
support. The older native packages still support offline ASR.

`./run-vad-with-paraformer.sh` accepts `silero` (default), `ten`, or `fire-red`:

```bash
./run-vad-with-paraformer.sh fire-red
```

The script downloads the selected VAD model and runs the stream-based example.
See the [VAD guide](../vad/README.md#vad-models-and-stream-api) for model links,
command-line options, and chunk/flush handling.
