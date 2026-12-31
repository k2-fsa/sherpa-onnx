# Introduction

This folder contains C API examples for [sherpa-onnx][sherpa-onnx].

Please refer to the documentation
https://k2-fsa.github.io/sherpa/onnx/c-api/index.html
for details.


## File descriptions

- [offline-tdnn-buffered-tokens-c-api.c](./offline-tdnn-buffered-tokens-c-api.c)
  shows how to load `tokens.txt` from an in-memory buffer for a non-streaming
  recognizer by setting `tokens_buf` and `tokens_buf_size` and leaving `tokens`
  unset. Setting both a non-empty buffer and a `tokens` path that exists fails
  validation.

- [zipformer-c-api.c](./zipformer-c-api.c) also shows the transducer settings
  for [TinyASR Zapformer](https://github.com/k2-fsa/sherpa-onnx/blob/master/scripts/tiny_asr/run.sh)
  and TinyASR Zipformer. Use the model files and token table from the same
  package with `greedy_search`.

- [Offline speaker diarization](./offline-speaker-diarization-c-api.c) and
  [streaming Nemotron 3 examples](../sherpa-onnx/c-api/docs/speaker-diarization.dox).

- [vad-whisper-c-api.c](./vad-whisper-c-api.c),
  [vad-moonshine-c-api.c](./vad-moonshine-c-api.c), and
  [vad-sense-voice-c-api.c](./vad-sense-voice-c-api.c) combine VAD with offline
  ASR. Each creates an independent VAD stream, feeds arbitrary audio chunks,
  processes ready windows, and consumes copied speech segments at the VAD
  sample rate. At EOF, `SherpaOnnxVoiceActivityDetectorFlushWithStream()` finishes
  the input and queues the final speech segment. The stream resamples internally;
  no separate resampling or model-window slicing is needed. See the
  [VAD stream usage guide](https://k2-fsa.github.io/sherpa/onnx/c-api/vad.html#vad_stream_usage)
  for the lifecycle, ownership rules, and sharing a detector between streams.

  A C++ counterpart is available for
  [SenseVoice](../cxx-api-examples/vad-sense-voice-cxx-api.cc).
  [vad-cxx-api.cc](../cxx-api-examples/vad-cxx-api.cc) removes silence from a
  file. The C++ microphone examples also use independent VAD streams and
  snapshots of ongoing speech for partial recognition.


- [vosk-c-api.c](./vosk-c-api.c) demonstrates non-streaming recognition with
  an exported Vosk ONNX model.

- [streaming-vosk-c-api.c](./streaming-vosk-c-api.c) demonstrates streaming
  recognition with an exported Vosk ONNX model.

- [decode-file-c-api.c](./decode-file-c-api.c) This file shows how to use the C API
  for speech recognition with a streaming model.

- [offline-tts-c-api.c](./offline-tts-c-api.c) This file shows how to use the C API
  to convert text to speech with a non-streaming model.

- [offline-machine-translation-c-api.c](./offline-machine-translation-c-api.c)
  shows how to configure the VoxNexus offline machine translation C API, set
  source text and stream options, receive chunk callbacks, and retrieve the
  result as JSON.

- [speech-enhancement-gtcrn-c-api.c](./speech-enhancement-gtcrn-c-api.c)
  This file shows how to use the C API for speech enhancement with GTCRN
  models.

- [speech-enhancement-dpdfnet-c-api.c](./speech-enhancement-dpdfnet-c-api.c)
  This file shows how to use the C API for speech enhancement with DPDFNet
  models. Use 16 kHz DPDFNet models such as `dpdfnet_baseline.onnx`,
  `dpdfnet2.onnx`, `dpdfnet4.onnx`, or `dpdfnet8.onnx` for downstream ASR and
  `dpdfnet2_48khz_hr.onnx` for 48 kHz enhancement output.

- [online-speech-enhancement-gtcrn-c-api.c](./online-speech-enhancement-gtcrn-c-api.c)
  This file shows how to use the C API for online speech enhancement with
  GTCRN models.

- [online-speech-enhancement-dpdfnet-c-api.c](./online-speech-enhancement-dpdfnet-c-api.c)
  This file shows how to use the C API for online speech enhancement with
  DPDFNet models. Use `dpdfnet_baseline.onnx`, `dpdfnet2.onnx`,
  `dpdfnet4.onnx`, or `dpdfnet8.onnx` for 16 kHz output.

- [speech-enhancement-voxlock-c-api.c](./speech-enhancement-voxlock-c-api.c)
  This file shows how to use the C API for target-speaker voice isolation with
  VoxLock.

- [speech-enhancement-voxlock-with-voice-sample-c-api.c](./speech-enhancement-voxlock-with-voice-sample-c-api.c)
  This file shows how to use the C API for VoxLock with a voice sample of the
  speaker to keep.

- [online-speech-enhancement-voxlock-c-api.c](./online-speech-enhancement-voxlock-c-api.c)
  This file shows how to use the C API for online target-speaker voice
  isolation with VoxLock.

- [online-speech-enhancement-voxlock-with-voice-sample-c-api.c](./online-speech-enhancement-voxlock-with-voice-sample-c-api.c)
  This file shows how to use the C API for online VoxLock with a voice sample.

[sherpa-onnx]: https://github.com/k2-fsa/sherpa-onnx
