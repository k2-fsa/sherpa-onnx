# Introduction

- [./_internal](./_internal) is for testing only. As a general user, you don't
need to care about it.

## Voice activity detection

The Go binding supports Silero VAD, TEN VAD, and FireRed VAD. See the
[Go examples](../../go-api-examples/README.md#voice-activity-detection) for
model downloads and runnable VAD, VAD+ASR, speaker identification, and language
identification examples.

Create independent streams with `vad.CreateStream()` and release each one with
`DeleteOnlineStream` before deleting its detector. Feed normalized mono samples
through `stream.AcceptWaveform(inputSampleRate, samples)`; the input rate may
be different from the model rate. `vad.SampleRate()` gives the rate of returned
speech segment samples and their start indices.

After every `vad.Process(stream)` call, check `vad.IsSpeechWithStream(stream)`
and drain `FrontWithStream`/`PopWithStream` while `!vad.IsEmptyWithStream(stream)`.
Do this inside the `IsReady` loop, before processing the next window. At the end
of a file, call `vad.FlushWithStream(stream)` and drain again even if `IsReady`
is false. `ResetWithStream` allows a stream to accept another recording;
`ClearWithStream` only discards queued segments. `CurrentSegmentWithStream`
returns a copy of ongoing speech without removing a completed segment.

`FrontWithStream` and `CurrentSegmentWithStream` return Go-owned copies, or
`nil` when no segment is available. The detector-level methods remain available
for backward compatibility. They use a private default stream managed in Go
and call only the C stream API. `AcceptWaveform` processes input automatically
at the loaded model's sample rate. After `Flush`, call `Reset` before supplying
another recording. The default stream is destroyed with its detector.
Model sample rate and window size can be left at
their defaults; examples feed short chunks based on audio duration instead of
model window sizes.

## Offline machine translation

The [VoxNexus example](../../go-api-examples/offline-machine-translation)
uses the INT4 model. See the [Go examples](../../go-api-examples/README.md)
for download, license and build instructions.

Create an engine with `NewOfflineMachineTranslation`, then call `CreateStream`.
Use `SetSourceText` to replace the input and clear the previous result. Options
set with `SetOption` persist on the stream. Supported keys are `source_language`,
`target_language`, `max_source_tokens`, `max_new_tokens` and `split_text`.
Use `HasOption` and `GetOption` to inspect overrides.

`TranslateStream` runs synchronously. Pass `nil` to translate without progress
notifications. To stop before the next chunk, return `false` from the callback.
`GetResult` and callback chunks are Go-owned copies. Check `Complete`,
`Cancelled` and `Error` before using the translation.
A chunk with `FinishReason == "max_new_tokens"` is incomplete.
Release each stream with `DeleteOfflineTextStream` before calling
`DeleteOfflineMachineTranslation`.
