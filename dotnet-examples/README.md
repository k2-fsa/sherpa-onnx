# Introduction

This folder contains C# API examples for [sherpa-onnx][sherpa-onnx].

Please refer to the documentation
https://k2-fsa.github.io/sherpa/onnx/csharp-api/index.html
for details.

- [./offline-machine-translation](./offline-machine-translation) Offline VoxNexus
  INT4 machine translation with reusable text streams and per-chunk progress.
  From the example directory, run `./run.sh` to download the released model and
  translate; `./run.sh --test` also verifies reuse, UTF-8 options and cancellation.
  The model is not Apache-2.0 licensed; read the [model license](https://huggingface.co/voxnexusai/VoxNexus-MT-0.6B/blob/main/LICENSE),
  [Gemma Terms](https://ai.google.dev/gemma/terms) and the archive's LICENSE,
  GEMMA_TERMS and NOTICE before use or redistribution.
- [./non-streaming-vosk-decode-files](./non-streaming-vosk-decode-files) Offline
  Vosk ONNX recognition with audio duration, elapsed seconds, and RTF.
- [./streaming-vosk-decode-files](./streaming-vosk-decode-files) Streaming
  Vosk ONNX recognition in 0.2-second chunks with timing information.
  Run `./run.sh` from either example directory to download the model and run it.
- [./vad](./vad) Stream-based Silero, TEN, and FireRed VAD for WAV files.
- [./vad-with-sense-voice](./vad-with-sense-voice) Stream-based VAD with
  SenseVoice ASR.
- [./vad-non-streaming-qwen3-asr](./vad-non-streaming-qwen3-asr),
  [./vad-non-streaming-asr-paraformer](./vad-non-streaming-asr-paraformer), and
  [./vad-non-streaming-funasr-nano](./vad-non-streaming-funasr-nano) show the
  same stream-based VAD workflow with Qwen3, Paraformer, and FunASR Nano.
  Each directory provides `run-silero-vad.sh`, `run-ten-vad.sh`, and
  `run-fire-red-vad.sh` to select Silero, TEN, or FireRed VAD.

- [./speech-enhancement-gtcrn](./speech-enhancement-gtcrn) It shows how to use
  the offline speech denoiser API with GTCRN models.
- [./speech-enhancement-dpdfnet](./speech-enhancement-dpdfnet) It shows how to
  use the offline speech denoiser API with DPDFNet models. Use 16 kHz DPDFNet
  models such as `dpdfnet_baseline.onnx`, `dpdfnet2.onnx`, `dpdfnet4.onnx`, or
  `dpdfnet8.onnx` for downstream ASR and `dpdfnet2_48khz_hr.onnx` for 48 kHz
  enhancement output.
- [./streaming-speech-enhancement-gtcrn](./streaming-speech-enhancement-gtcrn)
  It shows how to use the online speech denoiser API with GTCRN models.
- [./streaming-speech-enhancement-dpdfnet](./streaming-speech-enhancement-dpdfnet)
  It shows how to use the online speech denoiser API with DPDFNet models.

- [./speech-enhancement-voxlock](./speech-enhancement-voxlock) It shows how to
  use the offline speech denoiser API with VoxLock for target-speaker voice
  isolation.
- [./speech-enhancement-voxlock-with-voice-sample](./speech-enhancement-voxlock-with-voice-sample)
  It shows how to use the offline speech denoiser API with VoxLock and a voice
  sample of the speaker to keep.
- [./streaming-speech-enhancement-voxlock](./streaming-speech-enhancement-voxlock)
  It shows how to use the online speech denoiser API with VoxLock.
- [./streaming-speech-enhancement-voxlock-with-voice-sample](./streaming-speech-enhancement-voxlock-with-voice-sample)
  It shows how to use the online speech denoiser API with VoxLock and a voice
  sample of the speaker to keep.
- [./zipvoice-tts-lexicon](./zipvoice-tts-lexicon) It shows how to use ZipVoice for
  Chinese/English zero-shot text-to-speech with the lexicon text frontend.
- [./zipvoice-tts-play-lexicon](./zipvoice-tts-play-lexicon) It shows how to use
  ZipVoice for Chinese/English zero-shot text-to-speech with playback.

The TTS examples come in two text-frontend flavors:
- `*-lexicon` — a lexicon file, no external phonemizer
- `*-phonemize` — the text is phonemized outside of sherpa-onnx with
  [piper-phonemize](https://www.nuget.org/packages/com.github.csukuangfj.piper.phonemize)
  (see `./offline-tts-phonemize`, `./kitten-tts-phonemize`, `./kokoro-tts-phonemize`)

```bash
dotnet new console -n offline-tts-play-lexicon
dotnet sln ./sherpa-onnx.sln add ./offline-tts-play-lexicon
```

```bash
dotnet nuget locals all --list
dotnet nuget locals all --clear
```

[sherpa-onnx]: https://github.com/k2-fsa/sherpa-onnx
