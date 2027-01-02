# Introduction

This directory contains examples for the JAVA API of sherpa-onnx.

## Supported platforms

| OS | Architecture | Status |
|---|---|---|
| Linux | x64 | ✅ |
| Linux | ARM64 | ✅ |
| macOS | x64 (Intel) | ✅ |
| macOS | ARM64 (Apple Silicon) | ✅ |
| Windows | x64 | ✅ |
| Windows | ARM64 | ✅ |

# Usage

## Voice activity detection

Run `./run-vad.sh` to test silence removal and VAD+ASR with Silero and TEN.
The `VadRemoveSilence.java` and `VadAsr.java` examples select the VAD model
with `silero` or `ten`; they do not need a model-specific example file. The
ASR example uses Whisper tiny.en and SenseVoice.

Both examples feed 100 ms chunks to an `OnlineStream`; the stream accepts
arbitrary chunk sizes. They process ready input, drain completed segments, and
flush at end of input. Input chunks use the wave file sample rate. Segment
samples and timestamps use `vad.getSampleRate()`.

Microphone examples use the same stream-based processing in `VadMicStream.java`.
The microphone format and `acceptWaveform` call carry the input sample rate;
the VAD config does not set a sample rate or window size. Pass `ten` as the
first argument to a microphone runner to select TEN; Silero is the default.

## Offline machine translation

```bash
./run-offline-machine-translation.sh
```

The example downloads the INT4 VoxNexus-MT archive from the `mt-models`
release, translates a sample English sentence to Chinese, and prints the source
and translated text for each chunk. See
https://github.com/k2-fsa/sherpa-onnx/releases/tag/mt-models for other models.

## Non-streaming speech enhancement

```bash
./run-non-streaming-speech-enhancement-gtcrn.sh
./run-non-streaming-speech-enhancement-dpdfnet.sh

./run-non-streaming-speech-enhancement-voxlock.sh
./run-non-streaming-speech-enhancement-voxlock-with-voice-sample.sh
```

Use 16 kHz DPDFNet models such as
`dpdfnet_baseline.onnx`, `dpdfnet2.onnx`, `dpdfnet4.onnx`, or `dpdfnet8.onnx` for
downstream ASR and `dpdfnet2_48khz_hr.onnx` for 48 kHz enhancement output.

## Non-streaming speaker diarization

```bash
./run-offline-speaker-diarization.sh
```

## Streaming Speech recognition

```bash
./run-streaming-asr-from-mic-transducer.sh
./run-streaming-decode-file-ctc-hlg.sh
./run-streaming-decode-file-ctc.sh
./run-streaming-decode-file-paraformer.sh
./run-streaming-decode-file-tone-ctc.sh
./run-streaming-decode-file-transducer.sh
./run-streaming-decode-file-vosk.sh
```

## Non-Streaming Speech recognition

```bash
./run-non-streaming-decode-file-dolphin-ctc.sh
./run-non-streaming-decode-file-fire-red-asr-ctc.sh
./run-non-streaming-decode-file-fire-red-asr.sh
./run-non-streaming-decode-file-funasr-nano.sh
./run-non-streaming-decode-file-medasr-ctc.sh
./run-non-streaming-decode-file-moonshine.sh
./run-non-streaming-decode-file-moonshine-v2.sh
./run-non-streaming-decode-file-nemo-canary.sh
./run-non-streaming-decode-file-nemo.sh
./run-non-streaming-decode-file-omnilingual-asr-ctc.sh
./run-non-streaming-decode-file-paraformer.sh
./run-non-streaming-decode-file-sense-voice-with-hr.sh
./run-non-streaming-decode-file-sense-voice.sh
./run-non-streaming-decode-file-tele-speech-ctc.sh
./run-non-streaming-decode-file-transducer-hotwords.sh
./run-non-streaming-decode-file-transducer.sh
./run-non-streaming-decode-file-vosk.sh
./run-non-streaming-decode-file-w2v-bert-ctc.sh
./run-non-streaming-decode-file-wenet-ctc.sh
./run-non-streaming-decode-file-whisper-multiple.sh
./run-non-streaming-decode-file-whisper.sh
./run-non-streaming-decode-file-zipformer-ctc.sh
```

## Non-Streaming Speech recognition with homophone replacer

```bash
./run-non-streaming-decode-file-sense-voice-with-hr.sh
```

## Non-Streaming text-to-speech

```bash
./run-non-streaming-tts-coqui-de.sh
./run-non-streaming-tts-kitten-en-lexicon.sh
./run-non-streaming-tts-kokoro-en-lexicon.sh
./run-non-streaming-tts-kokoro-zh-en-lexicon.sh
./run-non-streaming-tts-matcha-en-lexicon.sh
./run-non-streaming-tts-matcha-zh-lexicon.sh
./run-non-streaming-tts-piper-en-with-callback-lexicon.sh
./run-non-streaming-tts-piper-en-lexicon.sh
./run-non-streaming-tts-piper-vi-lexicon.sh
./run-non-streaming-tts-vits-zh-lexicon.sh
./run-pocket-tts.sh
./run-zipvoice-tts-lexicon.sh
```

## Non-Streaming text-to-speech (Playback the audio as it is being generated)

```bash
./run-non-streaming-tts-piper-en-with-callback-lexicon.sh
```

## Spoken language identification

```bash
./run-spoken-language-identification-whisper.sh
```

## Add punctuations to text

The punctuation model supports both English and Chinese.

```bash
./run-offline-add-punctuation-zh-en.sh
./run-online-add-punctuation-zh-en.sh
```

## Audio tagging

```bash
./run-audio-tagging-zipformer-from-file.sh
./run-audio-tagging-ced-from-file.sh
```

## Speaker identification

```bash
./run-speaker-identification.sh
```

## VAD with a microphone

```bash
./run-vad-from-mic.sh
```

## VAD with a microphone + Non-streaming SenseVoice for speech recognition

```bash
./run-vad-from-mic-non-streaming-sense-voice.sh
```

## VAD with a microphone + Non-streaming Paraformer for speech recognition

```bash
./run-vad-from-mic-non-streaming-paraformer.sh
```

## VAD with a microphone + Non-streaming Whisper tiny.en for speech recognition

```bash
./run-vad-from-mic-non-streaming-whisper.sh
```
