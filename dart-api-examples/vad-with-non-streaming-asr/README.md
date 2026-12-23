# Introduction

This folder contains examples for non-streaming ASR + voice activity detection
with Dart API.

| File | Description|
|------|------------|
|[./bin/paraformer.dart](./bin/paraformer.dart)| Use a Paraformer model for speech recognition. See [./run-paraformer.sh](./run-paraformer.sh)|
|[./bin/sense-voice.dart](./bin/sense-voice.dart)| Use a SenseVoice Ctc model for speech recognition. See [./run-sense-voice-zh.sh](./run-sense-voice-zh.sh) and [./run-sense-voice-en.sh](./run-sense-voice-en.sh)|
|[./bin/telespeech-ctc.dart](./bin/telespeech-ctc.dart)| Use a TeleSpeech CTC model for speech recognition. See [./run-telespeech-ctc.sh](./run-telespeech-ctc.sh)|
|[./bin/whisper.dart](./bin/whisper.dart)| Use a Whisper model for speech recognition. See [./run-whisper.sh](./run-whisper.sh)|
|[./bin/zipformer-transducer.dart](./bin/zipformer-transducer.dart)| Use a Zipformer transducer model for speech recognition. See [./run-zipformer-transducer.sh](./run-zipformer-transducer.sh)|


## Select a VAD model

Every `run-*.sh` script accepts `silero` (default), `ten`, or `fire-red` and
downloads the selected model. For example:

```bash
./run-sense-voice-zh.sh silero
./run-sense-voice-zh.sh ten
./run-sense-voice-zh.sh fire-red
./run-sense-voice-en.sh fire-red
./run-whisper.sh ten
```

When invoking Dart directly, specify exactly one of `--silero-vad`,
`--ten-vad`, or `--fire-red-vad`. Model links and the stream processing rules
are in the [standalone VAD guide](../vad/README.md#vad-models-and-stream-api).
The same choices work with Paraformer, Moonshine, Dolphin CTC, TeleSpeech CTC,
Zipformer CTC, Zipformer transducer, Whisper, and both SenseVoice examples.
`sense-voice-2.dart` now uses a VAD stream to buffer partial input instead of
copying the full recording into a fixed-size circular buffer.

The examples feed 0.2-second chunks, including the final partial chunk, drain
segments immediately after each processed VAD window, and flush trailing
speech before cleanup. Segment sample rates and timestamps come from the
loaded VAD model. CI runs each example with all three VAD models.
