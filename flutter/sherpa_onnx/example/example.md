# sherpa-onnx app example

## Contents

- [Pre-built Flutter apps](#pre-built-flutter-apps)
  - [VAD from file](#vad-from-file)
  - [VAD from microphone](#vad-from-microphone)
  - [VAD + ASR from file](#vad--asr-from-file)
    - [Zipformer CTC (Chinese)](#zipformer-ctc-chinese)
    - [SenseVoice (Chinese/English/Japanese/Korean/Cantonese)](#sensevoice-chineseenglishjapanesekoreancantonese)
    - [Whisper tiny.en (English)](#whisper-tinyen-english)
    - [NeMo Parakeet TDT v2 (English)](#nemo-parakeet-tdt-v2-english)
    - [NeMo Parakeet TDT v3 (25 European languages)](#nemo-parakeet-tdt-v3-25-european-languages)
    - [Moonshine tiny (English)](#moonshine-tiny-english)
    - [Qwen3 ASR 0.6B (multilingual)](#qwen3-asr-06b-multilingual)
    - [FunASR Nano (Chinese/English/Japanese)](#funasr-nano-chineseenglishjapanese)
    - [FireRed ASR CTC v2 (Chinese/English)](#firered-asr-ctc-v2-chineseenglish)
  - [VAD + ASR from microphone](#vad--asr-from-microphone)
    - [Zipformer CTC (Chinese)](#zipformer-ctc-chinese-1)
    - [SenseVoice (Chinese/English/Japanese/Korean/Cantonese)](#sensevoice-chineseenglishjapanesekoreancantonese-1)
    - [Whisper tiny.en (English)](#whisper-tinyen-english-1)
    - [NeMo Parakeet TDT v2 (English)](#nemo-parakeet-tdt-v2-english-1)
    - [NeMo Parakeet TDT v3 (25 European languages)](#nemo-parakeet-tdt-v3-25-european-languages-1)
    - [Moonshine tiny (English)](#moonshine-tiny-english-1)
    - [Qwen3 ASR 0.6B (multilingual)](#qwen3-asr-06b-multilingual-1)
    - [FunASR Nano (Chinese/English/Japanese)](#funasr-nano-chineseenglishjapanese-1)
    - [FireRed ASR CTC v2 (Chinese/English)](#firered-asr-ctc-v2-chineseenglish-1)
  - [Streaming speech recognition](#streaming-speech-recognition)
    - [Streaming Zipformer Bilingual (Chinese/English)](#streaming-zipformer-bilingual-chineseenglish)
    - [Streaming Zipformer (English)](#streaming-zipformer-english)
    - [Streaming Zipformer WenetSpeech (Chinese)](#streaming-zipformer-wenetspeech-chinese)
    - [Streaming Zipformer (French)](#streaming-zipformer-french)
    - [X-ASR 960ms (Chinese/English, with punctuation)](#x-asr-960ms-chineseenglish-with-punctuation)
    - [Nemotron 3.5 ASR Streaming 560ms (multilingual)](#nemotron-35-asr-streaming-560ms-multilingual)
    - [X-ASR 480ms (Chinese/English, with punctuation)](#x-asr-480ms-chineseenglish-with-punctuation)
    - [Nemotron 3.5 ASR Streaming 1120ms (multilingual)](#nemotron-35-asr-streaming-1120ms-multilingual)
  - [Text to speech](#text-to-speech)
    - [VITS Piper en_US-amy-low (English)](#vits-piper-en_us-amy-low-english)
    - [VITS Piper zh_CN-xiao_ya-medium (Chinese)](#vits-piper-zh_cn-xiao_ya-medium-chinese)
    - [VITS Piper en_US-libritts_r-medium (English)](#vits-piper-en_us-libritts_r-medium-english)
    - [VITS Inflect en-nano-v2 (English)](#vits-inflect-en-nano-v2-english)
    - [Kokoro v0.19 (English)](#kokoro-v019-english)
    - [Kokoro v1.0 (Chinese/English)](#kokoro-v10-chineseenglish)
    - [Matcha en_US-ljspeech (English)](#matcha-en_us-ljspeech-english)
    - [Matcha zh-en (Chinese/English)](#matcha-zh-en-chineseenglish)
    - [Kitten Nano v0.1 (English)](#kitten-nano-v01-english)
    - [PocketTTS (multilingual)](#pockettts-multilingual)
    - [Supertonic 3 (multilingual)](#supertonic-3-multilingual)
  - [Offline punctuation restoration](#offline-punctuation-restoration)
  - [Online punctuation restoration](#online-punctuation-restoration)
- [Web demos](#web-demos)
- [Flutter source code](#flutter-source-code)
- [Pure dart-examples](#pure-dart-examples)

## Pre-built Flutter apps

Download pre-built Flutter apps for Android, Linux, macOS, Windows, and Web from
the [Flutter release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/flutter).
The tables below list the app packages, supported platforms, and model downloads.

Standalone VAD apps include one model, identified in the APK/ZIP filename and
the extracted ZIP folder:

| Name in app package | VAD model | Documentation |
|---|---|---|
| `silero-vad` | Silero VAD v4 | [Silero VAD](https://k2-fsa.github.io/sherpa/onnx/vad/silero-vad.html) |
| `ten-vad` | TEN VAD | [TEN VAD](https://k2-fsa.github.io/sherpa/onnx/vad/ten-vad.html) |
| `fire-red-vad` | FireRed VAD | [FireRed VAD](https://k2-fsa.github.io/sherpa/onnx/vad/firered-vad.html) |

For example, `flutter-vad-from-file-ten-vad-web.zip` includes TEN VAD, and
`flutter-vad-from-microphone-fire-red-vad-android-arm64-v8a.apk` includes FireRed
VAD. Older standalone VAD packages without a VAD model name use Silero VAD v4.

VAD + ASR apps are available with Silero, TEN, or FireRed VAD. Each package
uses the VAD model and ASR model named in its download filename. A FireRed ASR
package uses FireRed for recognition; the VAD model is selected independently.

### VAD from file

Each build includes one VAD model. The model is identified in the APK or ZIP filename and in the extracted ZIP folder.

| VAD model | Model file | Platform | App package |
|---|---|---|---|
| Silero VAD | [`silero_vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) | Android (arm64-v8a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-file-silero-vad-android-arm64-v8a.apk) |
| Silero VAD | [`silero_vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) | Android (armeabi-v7a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-file-silero-vad-android-armeabi-v7a.apk) |
| Silero VAD | [`silero_vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) | Android (x86_64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-file-silero-vad-android-x86_64.apk) |
| Silero VAD | [`silero_vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) | Linux (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-file-silero-vad-linux-x64.zip) |
| Silero VAD | [`silero_vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) | macOS | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-file-silero-vad-macos.zip) |
| Silero VAD | [`silero_vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) | Windows (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-file-silero-vad-win-x64.zip) |
| Silero VAD | [`silero_vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) | Web | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-file-silero-vad-web.zip) |
| TEN VAD | [`ten-vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) | Android (arm64-v8a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-file-ten-vad-android-arm64-v8a.apk) |
| TEN VAD | [`ten-vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) | Android (armeabi-v7a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-file-ten-vad-android-armeabi-v7a.apk) |
| TEN VAD | [`ten-vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) | Android (x86_64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-file-ten-vad-android-x86_64.apk) |
| TEN VAD | [`ten-vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) | Linux (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-file-ten-vad-linux-x64.zip) |
| TEN VAD | [`ten-vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) | macOS | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-file-ten-vad-macos.zip) |
| TEN VAD | [`ten-vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) | Windows (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-file-ten-vad-win-x64.zip) |
| TEN VAD | [`ten-vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) | Web | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-file-ten-vad-web.zip) |
| FireRed VAD | [`fire_red_vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx) | Android (arm64-v8a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-file-fire-red-vad-android-arm64-v8a.apk) |
| FireRed VAD | [`fire_red_vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx) | Android (armeabi-v7a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-file-fire-red-vad-android-armeabi-v7a.apk) |
| FireRed VAD | [`fire_red_vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx) | Android (x86_64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-file-fire-red-vad-android-x86_64.apk) |
| FireRed VAD | [`fire_red_vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx) | Linux (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-file-fire-red-vad-linux-x64.zip) |
| FireRed VAD | [`fire_red_vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx) | macOS | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-file-fire-red-vad-macos.zip) |
| FireRed VAD | [`fire_red_vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx) | Windows (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-file-fire-red-vad-win-x64.zip) |
| FireRed VAD | [`fire_red_vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx) | Web | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-file-fire-red-vad-web.zip) |

### VAD from microphone

Each build includes one VAD model. The model is identified in the APK or ZIP filename and in the extracted ZIP folder.

| VAD model | Model file | Platform | App package |
|---|---|---|---|
| Silero VAD | [`silero_vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) | Android (arm64-v8a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-microphone-silero-vad-android-arm64-v8a.apk) |
| Silero VAD | [`silero_vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) | Android (armeabi-v7a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-microphone-silero-vad-android-armeabi-v7a.apk) |
| Silero VAD | [`silero_vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) | Android (x86_64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-microphone-silero-vad-android-x86_64.apk) |
| Silero VAD | [`silero_vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) | Linux (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-microphone-silero-vad-linux-x64.zip) |
| Silero VAD | [`silero_vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) | macOS | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-microphone-silero-vad-macos.zip) |
| Silero VAD | [`silero_vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) | Windows (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-microphone-silero-vad-win-x64.zip) |
| Silero VAD | [`silero_vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) | Web | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-microphone-silero-vad-web.zip) |
| TEN VAD | [`ten-vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) | Android (arm64-v8a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-microphone-ten-vad-android-arm64-v8a.apk) |
| TEN VAD | [`ten-vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) | Android (armeabi-v7a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-microphone-ten-vad-android-armeabi-v7a.apk) |
| TEN VAD | [`ten-vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) | Android (x86_64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-microphone-ten-vad-android-x86_64.apk) |
| TEN VAD | [`ten-vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) | Linux (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-microphone-ten-vad-linux-x64.zip) |
| TEN VAD | [`ten-vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) | macOS | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-microphone-ten-vad-macos.zip) |
| TEN VAD | [`ten-vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) | Windows (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-microphone-ten-vad-win-x64.zip) |
| TEN VAD | [`ten-vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) | Web | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-microphone-ten-vad-web.zip) |
| FireRed VAD | [`fire_red_vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx) | Android (arm64-v8a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-microphone-fire-red-vad-android-arm64-v8a.apk) |
| FireRed VAD | [`fire_red_vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx) | Android (armeabi-v7a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-microphone-fire-red-vad-android-armeabi-v7a.apk) |
| FireRed VAD | [`fire_red_vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx) | Android (x86_64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-microphone-fire-red-vad-android-x86_64.apk) |
| FireRed VAD | [`fire_red_vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx) | Linux (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-microphone-fire-red-vad-linux-x64.zip) |
| FireRed VAD | [`fire_red_vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx) | macOS | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-microphone-fire-red-vad-macos.zip) |
| FireRed VAD | [`fire_red_vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx) | Windows (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-microphone-fire-red-vad-win-x64.zip) |
| FireRed VAD | [`fire_red_vad.onnx`](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx) | Web | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-from-microphone-fire-red-vad-web.zip) |

### VAD + ASR from file

Each ASR model below has packages for Silero, TEN, and FireRed VAD. The VAD model and ASR model are both included in each package filename.

#### Zipformer CTC (Chinese)

ASR model: [sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-ctc/icefall/zipformer.html) — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03.tar.bz2)

| Platform | [Silero VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) | [TEN VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) | [FireRed VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx) |
|---|---|---|---|
| Android (arm64-v8a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-zipformer-ctc-zh-android-arm64-v8a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-zipformer-ctc-zh-android-arm64-v8a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-zipformer-ctc-zh-android-arm64-v8a.apk) |
| Android (armeabi-v7a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-zipformer-ctc-zh-android-armeabi-v7a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-zipformer-ctc-zh-android-armeabi-v7a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-zipformer-ctc-zh-android-armeabi-v7a.apk) |
| Android (x86_64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-zipformer-ctc-zh-android-x86_64.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-zipformer-ctc-zh-android-x86_64.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-zipformer-ctc-zh-android-x86_64.apk) |
| Linux (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-zipformer-ctc-zh-linux-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-zipformer-ctc-zh-linux-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-zipformer-ctc-zh-linux-x64.zip) |
| macOS | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-zipformer-ctc-zh-macos.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-zipformer-ctc-zh-macos.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-zipformer-ctc-zh-macos.zip) |
| Windows (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-zipformer-ctc-zh-win-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-zipformer-ctc-zh-win-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-zipformer-ctc-zh-win-x64.zip) |
| Web | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-zipformer-ctc-zh-web.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-zipformer-ctc-zh-web.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-zipformer-ctc-zh-web.zip) |

#### SenseVoice (Chinese/English/Japanese/Korean/Cantonese)

ASR model: [sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17](https://k2-fsa.github.io/sherpa/onnx/sense-voice/) — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2)

| Platform | [Silero VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) | [TEN VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) | [FireRed VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx) |
|---|---|---|---|
| Android (arm64-v8a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-sense-voice-android-arm64-v8a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-sense-voice-android-arm64-v8a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-sense-voice-android-arm64-v8a.apk) |
| Android (armeabi-v7a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-sense-voice-android-armeabi-v7a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-sense-voice-android-armeabi-v7a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-sense-voice-android-armeabi-v7a.apk) |
| Android (x86_64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-sense-voice-android-x86_64.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-sense-voice-android-x86_64.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-sense-voice-android-x86_64.apk) |
| Linux (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-sense-voice-linux-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-sense-voice-linux-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-sense-voice-linux-x64.zip) |
| macOS | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-sense-voice-macos.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-sense-voice-macos.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-sense-voice-macos.zip) |
| Windows (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-sense-voice-win-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-sense-voice-win-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-sense-voice-win-x64.zip) |
| Web | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-sense-voice-web.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-sense-voice-web.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-sense-voice-web.zip) |

#### Whisper tiny.en (English)

ASR model: [sherpa-onnx-whisper-tiny.en](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/whisper/tiny.en.html) — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-tiny.en.tar.bz2)

| Platform | [Silero VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) | [TEN VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) | [FireRed VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx) |
|---|---|---|---|
| Android (arm64-v8a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-whisper-tiny-en-android-arm64-v8a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-whisper-tiny-en-android-arm64-v8a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-whisper-tiny-en-android-arm64-v8a.apk) |
| Android (armeabi-v7a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-whisper-tiny-en-android-armeabi-v7a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-whisper-tiny-en-android-armeabi-v7a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-whisper-tiny-en-android-armeabi-v7a.apk) |
| Android (x86_64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-whisper-tiny-en-android-x86_64.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-whisper-tiny-en-android-x86_64.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-whisper-tiny-en-android-x86_64.apk) |
| Linux (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-whisper-tiny-en-linux-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-whisper-tiny-en-linux-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-whisper-tiny-en-linux-x64.zip) |
| macOS | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-whisper-tiny-en-macos.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-whisper-tiny-en-macos.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-whisper-tiny-en-macos.zip) |
| Windows (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-whisper-tiny-en-win-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-whisper-tiny-en-win-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-whisper-tiny-en-win-x64.zip) |
| Web | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-whisper-tiny-en-web.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-whisper-tiny-en-web.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-whisper-tiny-en-web.zip) |

#### NeMo Parakeet TDT v2 (English)

ASR model: [sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-transducer/nemo-transducer-models.html#sherpa-onnx-nemo-parakeet-tdt-0-6b-v2-int8-english) — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2)

| Platform | [Silero VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) | [TEN VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) | [FireRed VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx) |
|---|---|---|---|
| Android (arm64-v8a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-nemo-parakeet-v2-en-android-arm64-v8a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-nemo-parakeet-v2-en-android-arm64-v8a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-nemo-parakeet-v2-en-android-arm64-v8a.apk) |
| Android (armeabi-v7a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-nemo-parakeet-v2-en-android-armeabi-v7a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-nemo-parakeet-v2-en-android-armeabi-v7a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-nemo-parakeet-v2-en-android-armeabi-v7a.apk) |
| Android (x86_64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-nemo-parakeet-v2-en-android-x86_64.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-nemo-parakeet-v2-en-android-x86_64.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-nemo-parakeet-v2-en-android-x86_64.apk) |
| Linux (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-nemo-parakeet-v2-en-linux-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-nemo-parakeet-v2-en-linux-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-nemo-parakeet-v2-en-linux-x64.zip) |
| macOS | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-nemo-parakeet-v2-en-macos.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-nemo-parakeet-v2-en-macos.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-nemo-parakeet-v2-en-macos.zip) |
| Windows (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-nemo-parakeet-v2-en-win-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-nemo-parakeet-v2-en-win-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-nemo-parakeet-v2-en-win-x64.zip) |
| Web | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-nemo-parakeet-v2-en-web.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-nemo-parakeet-v2-en-web.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-nemo-parakeet-v2-en-web.zip) |

#### NeMo Parakeet TDT v3 (25 European languages)

ASR model: [sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-transducer/nemo-transducer-models.html#sherpa-onnx-nemo-parakeet-tdt-0-6b-v3-int8-25-european-languages) — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2)

| Platform | [Silero VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) | [TEN VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) | [FireRed VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx) |
|---|---|---|---|
| Android (arm64-v8a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-nemo-parakeet-v3-eu-android-arm64-v8a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-nemo-parakeet-v3-eu-android-arm64-v8a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-nemo-parakeet-v3-eu-android-arm64-v8a.apk) |
| Android (armeabi-v7a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-nemo-parakeet-v3-eu-android-armeabi-v7a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-nemo-parakeet-v3-eu-android-armeabi-v7a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-nemo-parakeet-v3-eu-android-armeabi-v7a.apk) |
| Android (x86_64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-nemo-parakeet-v3-eu-android-x86_64.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-nemo-parakeet-v3-eu-android-x86_64.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-nemo-parakeet-v3-eu-android-x86_64.apk) |
| Linux (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-nemo-parakeet-v3-eu-linux-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-nemo-parakeet-v3-eu-linux-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-nemo-parakeet-v3-eu-linux-x64.zip) |
| macOS | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-nemo-parakeet-v3-eu-macos.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-nemo-parakeet-v3-eu-macos.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-nemo-parakeet-v3-eu-macos.zip) |
| Windows (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-nemo-parakeet-v3-eu-win-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-nemo-parakeet-v3-eu-win-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-nemo-parakeet-v3-eu-win-x64.zip) |
| Web | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-nemo-parakeet-v3-eu-web.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-nemo-parakeet-v3-eu-web.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-nemo-parakeet-v3-eu-web.zip) |

#### Moonshine tiny (English)

ASR model: [sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27](https://k2-fsa.github.io/sherpa/onnx/moonshine/models-v2.html#sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27-english) — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27.tar.bz2)

| Platform | [Silero VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) | [TEN VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) | [FireRed VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx) |
|---|---|---|---|
| Android (arm64-v8a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-moonshine-en-android-arm64-v8a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-moonshine-en-android-arm64-v8a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-moonshine-en-android-arm64-v8a.apk) |
| Android (armeabi-v7a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-moonshine-en-android-armeabi-v7a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-moonshine-en-android-armeabi-v7a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-moonshine-en-android-armeabi-v7a.apk) |
| Android (x86_64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-moonshine-en-android-x86_64.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-moonshine-en-android-x86_64.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-moonshine-en-android-x86_64.apk) |
| Linux (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-moonshine-en-linux-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-moonshine-en-linux-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-moonshine-en-linux-x64.zip) |
| macOS | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-moonshine-en-macos.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-moonshine-en-macos.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-moonshine-en-macos.zip) |
| Windows (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-moonshine-en-win-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-moonshine-en-win-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-moonshine-en-win-x64.zip) |
| Web | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-moonshine-en-web.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-moonshine-en-web.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-moonshine-en-web.zip) |

#### Qwen3 ASR 0.6B (multilingual)

ASR model: [sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25](https://k2-fsa.github.io/sherpa/onnx/qwen3-asr/pretrained.html#sherpa-onnx-qwen3-asr-0-6b-int8-2026-03-25) — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2)

| Platform | [Silero VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) | [TEN VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) | [FireRed VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx) |
|---|---|---|---|
| Android (arm64-v8a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-qwen3-asr-multi-android-arm64-v8a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-qwen3-asr-multi-android-arm64-v8a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-qwen3-asr-multi-android-arm64-v8a.apk) |
| Android (armeabi-v7a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-qwen3-asr-multi-android-armeabi-v7a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-qwen3-asr-multi-android-armeabi-v7a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-qwen3-asr-multi-android-armeabi-v7a.apk) |
| Android (x86_64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-qwen3-asr-multi-android-x86_64.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-qwen3-asr-multi-android-x86_64.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-qwen3-asr-multi-android-x86_64.apk) |
| Linux (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-qwen3-asr-multi-linux-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-qwen3-asr-multi-linux-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-qwen3-asr-multi-linux-x64.zip) |
| macOS | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-qwen3-asr-multi-macos.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-qwen3-asr-multi-macos.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-qwen3-asr-multi-macos.zip) |
| Windows (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-qwen3-asr-multi-win-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-qwen3-asr-multi-win-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-qwen3-asr-multi-win-x64.zip) |
| Web | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-qwen3-asr-multi-web.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-qwen3-asr-multi-web.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-qwen3-asr-multi-web.zip) |

#### FunASR Nano (Chinese/English/Japanese)

ASR model: [sherpa-onnx-funasr-nano-int8-2025-12-30](https://k2-fsa.github.io/sherpa/onnx/funasr-nano/pretrained.html#sherpa-onnx-funasr-nano-int8-2025-12-30-chinese-english-japanese) — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-funasr-nano-int8-2025-12-30.tar.bz2)

| Platform | [Silero VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) | [TEN VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) | [FireRed VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx) |
|---|---|---|---|
| Android (arm64-v8a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-funasr-nano-android-arm64-v8a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-funasr-nano-android-arm64-v8a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-funasr-nano-android-arm64-v8a.apk) |
| Android (armeabi-v7a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-funasr-nano-android-armeabi-v7a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-funasr-nano-android-armeabi-v7a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-funasr-nano-android-armeabi-v7a.apk) |
| Android (x86_64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-funasr-nano-android-x86_64.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-funasr-nano-android-x86_64.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-funasr-nano-android-x86_64.apk) |
| Linux (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-funasr-nano-linux-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-funasr-nano-linux-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-funasr-nano-linux-x64.zip) |
| macOS | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-funasr-nano-macos.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-funasr-nano-macos.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-funasr-nano-macos.zip) |
| Windows (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-funasr-nano-win-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-funasr-nano-win-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-funasr-nano-win-x64.zip) |
| Web | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-funasr-nano-web.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-funasr-nano-web.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-funasr-nano-web.zip) |

#### FireRed ASR CTC v2 (Chinese/English)

ASR model: [sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25](https://k2-fsa.github.io/sherpa/onnx/FireRedAsr/pretrained.html#sherpa-onnx-fire-red-asr2-ctc-zh-en-int8-2026-02-25-v2-ctc-chinese-english-20) — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25.tar.bz2)

| Platform | [Silero VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) | [TEN VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) | [FireRed VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx) |
|---|---|---|---|
| Android (arm64-v8a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-firered-ctc-zh-en-android-arm64-v8a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-firered-ctc-zh-en-android-arm64-v8a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-firered-ctc-zh-en-android-arm64-v8a.apk) |
| Android (armeabi-v7a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-firered-ctc-zh-en-android-armeabi-v7a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-firered-ctc-zh-en-android-armeabi-v7a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-firered-ctc-zh-en-android-armeabi-v7a.apk) |
| Android (x86_64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-firered-ctc-zh-en-android-x86_64.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-firered-ctc-zh-en-android-x86_64.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-firered-ctc-zh-en-android-x86_64.apk) |
| Linux (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-firered-ctc-zh-en-linux-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-firered-ctc-zh-en-linux-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-firered-ctc-zh-en-linux-x64.zip) |
| macOS | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-firered-ctc-zh-en-macos.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-firered-ctc-zh-en-macos.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-firered-ctc-zh-en-macos.zip) |
| Windows (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-firered-ctc-zh-en-win-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-firered-ctc-zh-en-win-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-firered-ctc-zh-en-win-x64.zip) |
| Web | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-silero-vad-firered-ctc-zh-en-web.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-ten-vad-firered-ctc-zh-en-web.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-file-fire-red-vad-firered-ctc-zh-en-web.zip) |

### VAD + ASR from microphone

Each ASR model below has packages for Silero, TEN, and FireRed VAD. The VAD model and ASR model are both included in each package filename.

#### Zipformer CTC (Chinese)

ASR model: [sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-ctc/icefall/zipformer.html) — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03.tar.bz2)

| Platform | [Silero VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) | [TEN VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) | [FireRed VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx) |
|---|---|---|---|
| Android (arm64-v8a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-zipformer-ctc-zh-android-arm64-v8a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-zipformer-ctc-zh-android-arm64-v8a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-zipformer-ctc-zh-android-arm64-v8a.apk) |
| Android (armeabi-v7a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-zipformer-ctc-zh-android-armeabi-v7a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-zipformer-ctc-zh-android-armeabi-v7a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-zipformer-ctc-zh-android-armeabi-v7a.apk) |
| Android (x86_64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-zipformer-ctc-zh-android-x86_64.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-zipformer-ctc-zh-android-x86_64.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-zipformer-ctc-zh-android-x86_64.apk) |
| Linux (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-zipformer-ctc-zh-linux-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-zipformer-ctc-zh-linux-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-zipformer-ctc-zh-linux-x64.zip) |
| macOS | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-zipformer-ctc-zh-macos.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-zipformer-ctc-zh-macos.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-zipformer-ctc-zh-macos.zip) |
| Windows (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-zipformer-ctc-zh-win-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-zipformer-ctc-zh-win-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-zipformer-ctc-zh-win-x64.zip) |
| Web | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-zipformer-ctc-zh-web.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-zipformer-ctc-zh-web.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-zipformer-ctc-zh-web.zip) |

#### SenseVoice (Chinese/English/Japanese/Korean/Cantonese)

ASR model: [sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17](https://k2-fsa.github.io/sherpa/onnx/sense-voice/) — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2)

| Platform | [Silero VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) | [TEN VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) | [FireRed VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx) |
|---|---|---|---|
| Android (arm64-v8a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-sense-voice-android-arm64-v8a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-sense-voice-android-arm64-v8a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-sense-voice-android-arm64-v8a.apk) |
| Android (armeabi-v7a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-sense-voice-android-armeabi-v7a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-sense-voice-android-armeabi-v7a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-sense-voice-android-armeabi-v7a.apk) |
| Android (x86_64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-sense-voice-android-x86_64.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-sense-voice-android-x86_64.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-sense-voice-android-x86_64.apk) |
| Linux (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-sense-voice-linux-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-sense-voice-linux-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-sense-voice-linux-x64.zip) |
| macOS | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-sense-voice-macos.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-sense-voice-macos.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-sense-voice-macos.zip) |
| Windows (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-sense-voice-win-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-sense-voice-win-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-sense-voice-win-x64.zip) |
| Web | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-sense-voice-web.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-sense-voice-web.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-sense-voice-web.zip) |

#### Whisper tiny.en (English)

ASR model: [sherpa-onnx-whisper-tiny.en](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/whisper/tiny.en.html) — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-tiny.en.tar.bz2)

| Platform | [Silero VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) | [TEN VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) | [FireRed VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx) |
|---|---|---|---|
| Android (arm64-v8a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-whisper-tiny-en-android-arm64-v8a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-whisper-tiny-en-android-arm64-v8a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-whisper-tiny-en-android-arm64-v8a.apk) |
| Android (armeabi-v7a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-whisper-tiny-en-android-armeabi-v7a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-whisper-tiny-en-android-armeabi-v7a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-whisper-tiny-en-android-armeabi-v7a.apk) |
| Android (x86_64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-whisper-tiny-en-android-x86_64.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-whisper-tiny-en-android-x86_64.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-whisper-tiny-en-android-x86_64.apk) |
| Linux (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-whisper-tiny-en-linux-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-whisper-tiny-en-linux-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-whisper-tiny-en-linux-x64.zip) |
| macOS | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-whisper-tiny-en-macos.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-whisper-tiny-en-macos.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-whisper-tiny-en-macos.zip) |
| Windows (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-whisper-tiny-en-win-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-whisper-tiny-en-win-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-whisper-tiny-en-win-x64.zip) |
| Web | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-whisper-tiny-en-web.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-whisper-tiny-en-web.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-whisper-tiny-en-web.zip) |

#### NeMo Parakeet TDT v2 (English)

ASR model: [sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-transducer/nemo-transducer-models.html#sherpa-onnx-nemo-parakeet-tdt-0-6b-v2-int8-english) — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2)

| Platform | [Silero VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) | [TEN VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) | [FireRed VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx) |
|---|---|---|---|
| Android (arm64-v8a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-nemo-parakeet-v2-en-android-arm64-v8a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-nemo-parakeet-v2-en-android-arm64-v8a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-nemo-parakeet-v2-en-android-arm64-v8a.apk) |
| Android (armeabi-v7a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-nemo-parakeet-v2-en-android-armeabi-v7a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-nemo-parakeet-v2-en-android-armeabi-v7a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-nemo-parakeet-v2-en-android-armeabi-v7a.apk) |
| Android (x86_64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-nemo-parakeet-v2-en-android-x86_64.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-nemo-parakeet-v2-en-android-x86_64.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-nemo-parakeet-v2-en-android-x86_64.apk) |
| Linux (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-nemo-parakeet-v2-en-linux-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-nemo-parakeet-v2-en-linux-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-nemo-parakeet-v2-en-linux-x64.zip) |
| macOS | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-nemo-parakeet-v2-en-macos.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-nemo-parakeet-v2-en-macos.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-nemo-parakeet-v2-en-macos.zip) |
| Windows (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-nemo-parakeet-v2-en-win-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-nemo-parakeet-v2-en-win-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-nemo-parakeet-v2-en-win-x64.zip) |
| Web | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-nemo-parakeet-v2-en-web.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-nemo-parakeet-v2-en-web.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-nemo-parakeet-v2-en-web.zip) |

#### NeMo Parakeet TDT v3 (25 European languages)

ASR model: [sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-transducer/nemo-transducer-models.html#sherpa-onnx-nemo-parakeet-tdt-0-6b-v3-int8-25-european-languages) — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2)

| Platform | [Silero VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) | [TEN VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) | [FireRed VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx) |
|---|---|---|---|
| Android (arm64-v8a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-nemo-parakeet-v3-eu-android-arm64-v8a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-nemo-parakeet-v3-eu-android-arm64-v8a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-nemo-parakeet-v3-eu-android-arm64-v8a.apk) |
| Android (armeabi-v7a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-nemo-parakeet-v3-eu-android-armeabi-v7a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-nemo-parakeet-v3-eu-android-armeabi-v7a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-nemo-parakeet-v3-eu-android-armeabi-v7a.apk) |
| Android (x86_64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-nemo-parakeet-v3-eu-android-x86_64.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-nemo-parakeet-v3-eu-android-x86_64.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-nemo-parakeet-v3-eu-android-x86_64.apk) |
| Linux (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-nemo-parakeet-v3-eu-linux-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-nemo-parakeet-v3-eu-linux-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-nemo-parakeet-v3-eu-linux-x64.zip) |
| macOS | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-nemo-parakeet-v3-eu-macos.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-nemo-parakeet-v3-eu-macos.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-nemo-parakeet-v3-eu-macos.zip) |
| Windows (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-nemo-parakeet-v3-eu-win-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-nemo-parakeet-v3-eu-win-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-nemo-parakeet-v3-eu-win-x64.zip) |
| Web | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-nemo-parakeet-v3-eu-web.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-nemo-parakeet-v3-eu-web.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-nemo-parakeet-v3-eu-web.zip) |

#### Moonshine tiny (English)

ASR model: [sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27](https://k2-fsa.github.io/sherpa/onnx/moonshine/models-v2.html#sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27-english) — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27.tar.bz2)

| Platform | [Silero VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) | [TEN VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) | [FireRed VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx) |
|---|---|---|---|
| Android (arm64-v8a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-moonshine-en-android-arm64-v8a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-moonshine-en-android-arm64-v8a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-moonshine-en-android-arm64-v8a.apk) |
| Android (armeabi-v7a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-moonshine-en-android-armeabi-v7a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-moonshine-en-android-armeabi-v7a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-moonshine-en-android-armeabi-v7a.apk) |
| Android (x86_64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-moonshine-en-android-x86_64.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-moonshine-en-android-x86_64.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-moonshine-en-android-x86_64.apk) |
| Linux (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-moonshine-en-linux-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-moonshine-en-linux-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-moonshine-en-linux-x64.zip) |
| macOS | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-moonshine-en-macos.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-moonshine-en-macos.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-moonshine-en-macos.zip) |
| Windows (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-moonshine-en-win-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-moonshine-en-win-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-moonshine-en-win-x64.zip) |
| Web | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-moonshine-en-web.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-moonshine-en-web.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-moonshine-en-web.zip) |

#### Qwen3 ASR 0.6B (multilingual)

ASR model: [sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25](https://k2-fsa.github.io/sherpa/onnx/qwen3-asr/pretrained.html#sherpa-onnx-qwen3-asr-0-6b-int8-2026-03-25) — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2)

| Platform | [Silero VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) | [TEN VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) | [FireRed VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx) |
|---|---|---|---|
| Android (arm64-v8a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-qwen3-asr-multi-android-arm64-v8a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-qwen3-asr-multi-android-arm64-v8a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-qwen3-asr-multi-android-arm64-v8a.apk) |
| Android (armeabi-v7a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-qwen3-asr-multi-android-armeabi-v7a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-qwen3-asr-multi-android-armeabi-v7a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-qwen3-asr-multi-android-armeabi-v7a.apk) |
| Android (x86_64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-qwen3-asr-multi-android-x86_64.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-qwen3-asr-multi-android-x86_64.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-qwen3-asr-multi-android-x86_64.apk) |
| Linux (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-qwen3-asr-multi-linux-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-qwen3-asr-multi-linux-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-qwen3-asr-multi-linux-x64.zip) |
| macOS | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-qwen3-asr-multi-macos.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-qwen3-asr-multi-macos.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-qwen3-asr-multi-macos.zip) |
| Windows (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-qwen3-asr-multi-win-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-qwen3-asr-multi-win-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-qwen3-asr-multi-win-x64.zip) |
| Web | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-qwen3-asr-multi-web.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-qwen3-asr-multi-web.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-qwen3-asr-multi-web.zip) |

#### FunASR Nano (Chinese/English/Japanese)

ASR model: [sherpa-onnx-funasr-nano-int8-2025-12-30](https://k2-fsa.github.io/sherpa/onnx/funasr-nano/pretrained.html#sherpa-onnx-funasr-nano-int8-2025-12-30-chinese-english-japanese) — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-funasr-nano-int8-2025-12-30.tar.bz2)

| Platform | [Silero VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) | [TEN VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) | [FireRed VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx) |
|---|---|---|---|
| Android (arm64-v8a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-funasr-nano-android-arm64-v8a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-funasr-nano-android-arm64-v8a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-funasr-nano-android-arm64-v8a.apk) |
| Android (armeabi-v7a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-funasr-nano-android-armeabi-v7a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-funasr-nano-android-armeabi-v7a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-funasr-nano-android-armeabi-v7a.apk) |
| Android (x86_64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-funasr-nano-android-x86_64.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-funasr-nano-android-x86_64.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-funasr-nano-android-x86_64.apk) |
| Linux (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-funasr-nano-linux-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-funasr-nano-linux-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-funasr-nano-linux-x64.zip) |
| macOS | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-funasr-nano-macos.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-funasr-nano-macos.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-funasr-nano-macos.zip) |
| Windows (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-funasr-nano-win-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-funasr-nano-win-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-funasr-nano-win-x64.zip) |
| Web | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-funasr-nano-web.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-funasr-nano-web.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-funasr-nano-web.zip) |

#### FireRed ASR CTC v2 (Chinese/English)

ASR model: [sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25](https://k2-fsa.github.io/sherpa/onnx/FireRedAsr/pretrained.html#sherpa-onnx-fire-red-asr2-ctc-zh-en-int8-2026-02-25-v2-ctc-chinese-english-20) — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25.tar.bz2)

| Platform | [Silero VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) | [TEN VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) | [FireRed VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx) |
|---|---|---|---|
| Android (arm64-v8a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-firered-ctc-zh-en-android-arm64-v8a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-firered-ctc-zh-en-android-arm64-v8a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-firered-ctc-zh-en-android-arm64-v8a.apk) |
| Android (armeabi-v7a) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-firered-ctc-zh-en-android-armeabi-v7a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-firered-ctc-zh-en-android-armeabi-v7a.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-firered-ctc-zh-en-android-armeabi-v7a.apk) |
| Android (x86_64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-firered-ctc-zh-en-android-x86_64.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-firered-ctc-zh-en-android-x86_64.apk) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-firered-ctc-zh-en-android-x86_64.apk) |
| Linux (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-firered-ctc-zh-en-linux-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-firered-ctc-zh-en-linux-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-firered-ctc-zh-en-linux-x64.zip) |
| macOS | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-firered-ctc-zh-en-macos.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-firered-ctc-zh-en-macos.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-firered-ctc-zh-en-macos.zip) |
| Windows (x64) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-firered-ctc-zh-en-win-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-firered-ctc-zh-en-win-x64.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-firered-ctc-zh-en-win-x64.zip) |
| Web | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-silero-vad-firered-ctc-zh-en-web.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-ten-vad-firered-ctc-zh-en-web.zip) | [Download](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-vad-non-streaming-asr-from-microphone-fire-red-vad-firered-ctc-zh-en-web.zip) |

### Streaming speech recognition

#### Streaming Zipformer Bilingual (Chinese/English)

ASR model: [sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-transducer/zipformer-transducer-models.html#csukuangfj-sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20-bilingual-chinese-english) — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20.tar.bz2)

| Platform | File |
|---|---|
| Android (arm64-v8a) | [flutter-streaming_asr-sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20-arm64-v8a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20-arm64-v8a.apk) |
| Android (armeabi-v7a) | [flutter-streaming_asr-sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20-armeabi-v7a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20-armeabi-v7a.apk) |
| Android (x86_64) | [flutter-streaming_asr-sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20-x86_64.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20-x86_64.apk) |
| Linux (x64) | [flutter-streaming_asr-sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20-linux-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20-linux-x64.zip) |
| macOS | [flutter-streaming_asr-sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20-macos.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20-macos.zip) |
| Windows (x64) | [flutter-streaming_asr-sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20-win-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20-win-x64.zip) |

#### Streaming Zipformer (English)

ASR model: [sherpa-onnx-streaming-zipformer-en-2023-06-26](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-transducer/zipformer-transducer-models.html#csukuangfj-sherpa-onnx-streaming-zipformer-en-2023-06-26-english) — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-en-2023-06-26.tar.bz2)

| Platform | File |
|---|---|
| Android (arm64-v8a) | [flutter-streaming_asr-sherpa-onnx-streaming-zipformer-en-2023-06-26-arm64-v8a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-streaming-zipformer-en-2023-06-26-arm64-v8a.apk) |
| Android (armeabi-v7a) | [flutter-streaming_asr-sherpa-onnx-streaming-zipformer-en-2023-06-26-armeabi-v7a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-streaming-zipformer-en-2023-06-26-armeabi-v7a.apk) |
| Android (x86_64) | [flutter-streaming_asr-sherpa-onnx-streaming-zipformer-en-2023-06-26-x86_64.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-streaming-zipformer-en-2023-06-26-x86_64.apk) |
| Linux (x64) | [flutter-streaming_asr-sherpa-onnx-streaming-zipformer-en-2023-06-26-linux-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-streaming-zipformer-en-2023-06-26-linux-x64.zip) |
| macOS | [flutter-streaming_asr-sherpa-onnx-streaming-zipformer-en-2023-06-26-macos.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-streaming-zipformer-en-2023-06-26-macos.zip) |
| Windows (x64) | [flutter-streaming_asr-sherpa-onnx-streaming-zipformer-en-2023-06-26-win-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-streaming-zipformer-en-2023-06-26-win-x64.zip) |

#### Streaming Zipformer WenetSpeech (Chinese)

ASR model: [icefall-asr-zipformer-streaming-wenetspeech-20230615](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-transducer/zipformer-transducer-models.html#pkufool-icefall-asr-zipformer-streaming-wenetspeech-20230615-chinese) — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/icefall-asr-zipformer-streaming-wenetspeech-20230615.tar.bz2)

| Platform | File |
|---|---|
| Android (arm64-v8a) | [flutter-streaming_asr-icefall-asr-zipformer-streaming-wenetspeech-20230615-arm64-v8a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-icefall-asr-zipformer-streaming-wenetspeech-20230615-arm64-v8a.apk) |
| Android (armeabi-v7a) | [flutter-streaming_asr-icefall-asr-zipformer-streaming-wenetspeech-20230615-armeabi-v7a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-icefall-asr-zipformer-streaming-wenetspeech-20230615-armeabi-v7a.apk) |
| Android (x86_64) | [flutter-streaming_asr-icefall-asr-zipformer-streaming-wenetspeech-20230615-x86_64.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-icefall-asr-zipformer-streaming-wenetspeech-20230615-x86_64.apk) |
| Linux (x64) | [flutter-streaming_asr-icefall-asr-zipformer-streaming-wenetspeech-20230615-linux-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-icefall-asr-zipformer-streaming-wenetspeech-20230615-linux-x64.zip) |
| macOS | [flutter-streaming_asr-icefall-asr-zipformer-streaming-wenetspeech-20230615-macos.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-icefall-asr-zipformer-streaming-wenetspeech-20230615-macos.zip) |
| Windows (x64) | [flutter-streaming_asr-icefall-asr-zipformer-streaming-wenetspeech-20230615-win-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-icefall-asr-zipformer-streaming-wenetspeech-20230615-win-x64.zip) |

#### Streaming Zipformer (French)

ASR model: [sherpa-onnx-streaming-zipformer-fr-2023-04-14](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-transducer/zipformer-transducer-models.html#shaojieli-sherpa-onnx-streaming-zipformer-fr-2023-04-14-french) — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-fr-2023-04-14.tar.bz2)

| Platform | File |
|---|---|
| Android (arm64-v8a) | [flutter-streaming_asr-sherpa-onnx-streaming-zipformer-fr-2023-04-14-arm64-v8a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-streaming-zipformer-fr-2023-04-14-arm64-v8a.apk) |
| Android (armeabi-v7a) | [flutter-streaming_asr-sherpa-onnx-streaming-zipformer-fr-2023-04-14-armeabi-v7a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-streaming-zipformer-fr-2023-04-14-armeabi-v7a.apk) |
| Android (x86_64) | [flutter-streaming_asr-sherpa-onnx-streaming-zipformer-fr-2023-04-14-x86_64.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-streaming-zipformer-fr-2023-04-14-x86_64.apk) |
| Linux (x64) | [flutter-streaming_asr-sherpa-onnx-streaming-zipformer-fr-2023-04-14-linux-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-streaming-zipformer-fr-2023-04-14-linux-x64.zip) |
| macOS | [flutter-streaming_asr-sherpa-onnx-streaming-zipformer-fr-2023-04-14-macos.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-streaming-zipformer-fr-2023-04-14-macos.zip) |
| Windows (x64) | [flutter-streaming_asr-sherpa-onnx-streaming-zipformer-fr-2023-04-14-win-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-streaming-zipformer-fr-2023-04-14-win-x64.zip) |

#### X-ASR 960ms (Chinese/English, with punctuation)

ASR model: sherpa-onnx-x-asr-960ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05 — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-x-asr-960ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05.tar.bz2)

| Platform | File |
|---|---|
| Android (arm64-v8a) | [flutter-streaming_asr-sherpa-onnx-x-asr-960ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05-arm64-v8a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-x-asr-960ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05-arm64-v8a.apk) |
| Android (armeabi-v7a) | [flutter-streaming_asr-sherpa-onnx-x-asr-960ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05-armeabi-v7a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-x-asr-960ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05-armeabi-v7a.apk) |
| Android (x86_64) | [flutter-streaming_asr-sherpa-onnx-x-asr-960ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05-x86_64.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-x-asr-960ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05-x86_64.apk) |
| Linux (x64) | [flutter-streaming_asr-sherpa-onnx-x-asr-960ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05-linux-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-x-asr-960ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05-linux-x64.zip) |
| macOS | [flutter-streaming_asr-sherpa-onnx-x-asr-960ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05-macos.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-x-asr-960ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05-macos.zip) |
| Windows (x64) | [flutter-streaming_asr-sherpa-onnx-x-asr-960ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05-win-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-x-asr-960ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05-win-x64.zip) |

#### Nemotron 3.5 ASR Streaming 560ms (multilingual)

ASR model: sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11 — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11.tar.bz2)

| Platform | File |
|---|---|
| Android (arm64-v8a) | [flutter-streaming_asr-sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11-arm64-v8a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11-arm64-v8a.apk) |
| Android (armeabi-v7a) | [flutter-streaming_asr-sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11-armeabi-v7a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11-armeabi-v7a.apk) |
| Android (x86_64) | [flutter-streaming_asr-sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11-x86_64.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11-x86_64.apk) |
| Linux (x64) | [flutter-streaming_asr-sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11-linux-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11-linux-x64.zip) |
| macOS | [flutter-streaming_asr-sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11-macos.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11-macos.zip) |
| Windows (x64) | [flutter-streaming_asr-sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11-win-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11-win-x64.zip) |

#### X-ASR 480ms (Chinese/English, with punctuation)

ASR model: sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05 — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05.tar.bz2)

| Platform | File |
|---|---|
| Android (arm64-v8a) | [flutter-streaming_asr-sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05-arm64-v8a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05-arm64-v8a.apk) |
| Android (armeabi-v7a) | [flutter-streaming_asr-sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05-armeabi-v7a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05-armeabi-v7a.apk) |
| Android (x86_64) | [flutter-streaming_asr-sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05-x86_64.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05-x86_64.apk) |
| Linux (x64) | [flutter-streaming_asr-sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05-linux-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05-linux-x64.zip) |
| macOS | [flutter-streaming_asr-sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05-macos.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05-macos.zip) |
| Windows (x64) | [flutter-streaming_asr-sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05-win-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05-win-x64.zip) |

#### Nemotron 3.5 ASR Streaming 1120ms (multilingual)

ASR model: sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-1120ms-int8-2026-06-11 — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-1120ms-int8-2026-06-11.tar.bz2)

| Platform | File |
|---|---|
| Android (arm64-v8a) | [flutter-streaming_asr-sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-1120ms-int8-2026-06-11-arm64-v8a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-1120ms-int8-2026-06-11-arm64-v8a.apk) |
| Android (armeabi-v7a) | [flutter-streaming_asr-sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-1120ms-int8-2026-06-11-armeabi-v7a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-1120ms-int8-2026-06-11-armeabi-v7a.apk) |
| Android (x86_64) | [flutter-streaming_asr-sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-1120ms-int8-2026-06-11-x86_64.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-1120ms-int8-2026-06-11-x86_64.apk) |
| Linux (x64) | [flutter-streaming_asr-sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-1120ms-int8-2026-06-11-linux-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-1120ms-int8-2026-06-11-linux-x64.zip) |
| macOS | [flutter-streaming_asr-sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-1120ms-int8-2026-06-11-macos.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-1120ms-int8-2026-06-11-macos.zip) |
| Windows (x64) | [flutter-streaming_asr-sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-1120ms-int8-2026-06-11-win-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-streaming_asr-sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-1120ms-int8-2026-06-11-win-x64.zip) |

### Text to speech

#### VITS Piper en_US-amy-low (English)

TTS model: [vits-piper-en_US-amy-low](https://k2-fsa.github.io/sherpa/onnx/tts/all/English/vits-piper-en_US-amy-low.html) — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-en_US-amy-low.tar.bz2)

| Platform | File |
|---|---|
| Android (arm64-v8a) | [flutter-tts-vits-piper-en_US-amy-low-arm64-v8a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-vits-piper-en_US-amy-low-arm64-v8a.apk) |
| Android (armeabi-v7a) | [flutter-tts-vits-piper-en_US-amy-low-armeabi-v7a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-vits-piper-en_US-amy-low-armeabi-v7a.apk) |
| Android (x86_64) | [flutter-tts-vits-piper-en_US-amy-low-x86_64.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-vits-piper-en_US-amy-low-x86_64.apk) |
| Linux (x64) | [flutter-tts-vits-piper-en_US-amy-low-linux-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-vits-piper-en_US-amy-low-linux-x64.zip) |
| macOS | [flutter-tts-vits-piper-en_US-amy-low-macos.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-vits-piper-en_US-amy-low-macos.zip) |
| Windows (x64) | [flutter-tts-vits-piper-en_US-amy-low-win-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-vits-piper-en_US-amy-low-win-x64.zip) |
| Web | [flutter-tts-vits-piper-en_US-amy-low-web.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-vits-piper-en_US-amy-low-web.zip) |

#### VITS Piper zh_CN-xiao_ya-medium (Chinese)

TTS model: [vits-piper-zh_CN-xiao_ya-medium](https://k2-fsa.github.io/sherpa/onnx/tts/all/Chinese/vits-piper-zh_CN-xiao_ya-medium.html) — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-zh_CN-xiao_ya-medium.tar.bz2)

| Platform | File |
|---|---|
| Android (arm64-v8a) | [flutter-tts-vits-piper-zh_CN-xiao_ya-medium-arm64-v8a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-vits-piper-zh_CN-xiao_ya-medium-arm64-v8a.apk) |
| Android (armeabi-v7a) | [flutter-tts-vits-piper-zh_CN-xiao_ya-medium-armeabi-v7a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-vits-piper-zh_CN-xiao_ya-medium-armeabi-v7a.apk) |
| Android (x86_64) | [flutter-tts-vits-piper-zh_CN-xiao_ya-medium-x86_64.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-vits-piper-zh_CN-xiao_ya-medium-x86_64.apk) |
| Linux (x64) | [flutter-tts-vits-piper-zh_CN-xiao_ya-medium-linux-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-vits-piper-zh_CN-xiao_ya-medium-linux-x64.zip) |
| macOS | [flutter-tts-vits-piper-zh_CN-xiao_ya-medium-macos.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-vits-piper-zh_CN-xiao_ya-medium-macos.zip) |
| Windows (x64) | [flutter-tts-vits-piper-zh_CN-xiao_ya-medium-win-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-vits-piper-zh_CN-xiao_ya-medium-win-x64.zip) |
| Web | [flutter-tts-vits-piper-zh_CN-xiao_ya-medium-web.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-vits-piper-zh_CN-xiao_ya-medium-web.zip) |

#### VITS Piper en_US-libritts_r-medium (English)

TTS model: [vits-piper-en_US-libritts_r-medium](https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/vits.html#vits-piper-en-us-libritts-r-medium-english-904-speakers) — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-en_US-libritts_r-medium.tar.bz2)

| Platform | File |
|---|---|
| Android (arm64-v8a) | [flutter-tts-vits-piper-en_US-libritts_r-medium-arm64-v8a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-vits-piper-en_US-libritts_r-medium-arm64-v8a.apk) |
| Android (armeabi-v7a) | [flutter-tts-vits-piper-en_US-libritts_r-medium-armeabi-v7a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-vits-piper-en_US-libritts_r-medium-armeabi-v7a.apk) |
| Android (x86_64) | [flutter-tts-vits-piper-en_US-libritts_r-medium-x86_64.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-vits-piper-en_US-libritts_r-medium-x86_64.apk) |
| Linux (x64) | [flutter-tts-vits-piper-en_US-libritts_r-medium-linux-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-vits-piper-en_US-libritts_r-medium-linux-x64.zip) |
| macOS | [flutter-tts-vits-piper-en_US-libritts_r-medium-macos.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-vits-piper-en_US-libritts_r-medium-macos.zip) |
| Windows (x64) | [flutter-tts-vits-piper-en_US-libritts_r-medium-win-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-vits-piper-en_US-libritts_r-medium-win-x64.zip) |
| Web | [flutter-tts-vits-piper-en_US-libritts_r-medium-web.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-vits-piper-en_US-libritts_r-medium-web.zip) |

#### VITS Inflect en-nano-v2 (English)

TTS model: [vits-inflect-en-nano-v2](https://k2-fsa.github.io/sherpa/onnx/tts/all/English/vits-inflect-en-nano-v2.html) — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-inflect-en-nano-v2.tar.bz2)

| Platform | File |
|---|---|
| Android (arm64-v8a) | [flutter-tts-vits-inflect-en-nano-v2-arm64-v8a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-vits-inflect-en-nano-v2-arm64-v8a.apk) |
| Android (armeabi-v7a) | [flutter-tts-vits-inflect-en-nano-v2-armeabi-v7a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-vits-inflect-en-nano-v2-armeabi-v7a.apk) |
| Android (x86_64) | [flutter-tts-vits-inflect-en-nano-v2-x86_64.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-vits-inflect-en-nano-v2-x86_64.apk) |
| Linux (x64) | [flutter-tts-vits-inflect-en-nano-v2-linux-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-vits-inflect-en-nano-v2-linux-x64.zip) |
| macOS | [flutter-tts-vits-inflect-en-nano-v2-macos.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-vits-inflect-en-nano-v2-macos.zip) |
| Windows (x64) | [flutter-tts-vits-inflect-en-nano-v2-win-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-vits-inflect-en-nano-v2-win-x64.zip) |
| Web | [flutter-tts-vits-inflect-en-nano-v2-web.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-vits-inflect-en-nano-v2-web.zip) |

#### Kokoro v0.19 (English)

TTS model: [kokoro-int8-en-v0_19](https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/kokoro.html#kokoro-en-v0-19-english-11-speakers) — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-int8-en-v0_19.tar.bz2)

| Platform | File |
|---|---|
| Android (arm64-v8a) | [flutter-tts-kokoro-int8-en-v0_19-arm64-v8a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-kokoro-int8-en-v0_19-arm64-v8a.apk) |
| Android (armeabi-v7a) | [flutter-tts-kokoro-int8-en-v0_19-armeabi-v7a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-kokoro-int8-en-v0_19-armeabi-v7a.apk) |
| Android (x86_64) | [flutter-tts-kokoro-int8-en-v0_19-x86_64.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-kokoro-int8-en-v0_19-x86_64.apk) |
| Linux (x64) | [flutter-tts-kokoro-int8-en-v0_19-linux-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-kokoro-int8-en-v0_19-linux-x64.zip) |
| macOS | [flutter-tts-kokoro-int8-en-v0_19-macos.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-kokoro-int8-en-v0_19-macos.zip) |
| Windows (x64) | [flutter-tts-kokoro-int8-en-v0_19-win-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-kokoro-int8-en-v0_19-win-x64.zip) |
| Web | [flutter-tts-kokoro-int8-en-v0_19-web.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-kokoro-int8-en-v0_19-web.zip) |

#### Kokoro v1.0 (Chinese/English)

TTS model: [kokoro-multi-lang-v1_0](https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/kokoro.html#kokoro-multi-lang-v1-0-chinese-english-53-speakers) — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-multi-lang-v1_0.tar.bz2)

| Platform | File |
|---|---|
| Android (arm64-v8a) | [flutter-tts-kokoro-multi-lang-v1_0-arm64-v8a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-kokoro-multi-lang-v1_0-arm64-v8a.apk) |
| Android (armeabi-v7a) | [flutter-tts-kokoro-multi-lang-v1_0-armeabi-v7a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-kokoro-multi-lang-v1_0-armeabi-v7a.apk) |
| Android (x86_64) | [flutter-tts-kokoro-multi-lang-v1_0-x86_64.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-kokoro-multi-lang-v1_0-x86_64.apk) |
| Linux (x64) | [flutter-tts-kokoro-multi-lang-v1_0-linux-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-kokoro-multi-lang-v1_0-linux-x64.zip) |
| macOS | [flutter-tts-kokoro-multi-lang-v1_0-macos.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-kokoro-multi-lang-v1_0-macos.zip) |
| Windows (x64) | [flutter-tts-kokoro-multi-lang-v1_0-win-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-kokoro-multi-lang-v1_0-win-x64.zip) |
| Web | [flutter-tts-kokoro-multi-lang-v1_0-web.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-kokoro-multi-lang-v1_0-web.zip) |

#### Matcha en_US-ljspeech (English)

TTS model: [matcha-icefall-en_US-ljspeech](https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/matcha.html#matcha-icefall-en-us-ljspeech-american-english-1-female-speaker) — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/matcha-icefall-en_US-ljspeech.tar.bz2)

| Platform | File |
|---|---|
| Android (arm64-v8a) | [flutter-tts-matcha-icefall-en_US-ljspeech-arm64-v8a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-matcha-icefall-en_US-ljspeech-arm64-v8a.apk) |
| Android (armeabi-v7a) | [flutter-tts-matcha-icefall-en_US-ljspeech-armeabi-v7a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-matcha-icefall-en_US-ljspeech-armeabi-v7a.apk) |
| Android (x86_64) | [flutter-tts-matcha-icefall-en_US-ljspeech-x86_64.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-matcha-icefall-en_US-ljspeech-x86_64.apk) |
| Linux (x64) | [flutter-tts-matcha-icefall-en_US-ljspeech-linux-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-matcha-icefall-en_US-ljspeech-linux-x64.zip) |
| macOS | [flutter-tts-matcha-icefall-en_US-ljspeech-macos.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-matcha-icefall-en_US-ljspeech-macos.zip) |
| Windows (x64) | [flutter-tts-matcha-icefall-en_US-ljspeech-win-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-matcha-icefall-en_US-ljspeech-win-x64.zip) |
| Web | [flutter-tts-matcha-icefall-en_US-ljspeech-web.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-matcha-icefall-en_US-ljspeech-web.zip) |

#### Matcha zh-en (Chinese/English)

TTS model: [matcha-icefall-zh-en](https://k2-fsa.github.io/sherpa/onnx/tts/all/Chinese-English/matcha-icefall-zh-en.html) — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/matcha-icefall-zh-en.tar.bz2)

| Platform | File |
|---|---|
| Android (arm64-v8a) | [flutter-tts-matcha-icefall-zh-en-arm64-v8a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-matcha-icefall-zh-en-arm64-v8a.apk) |
| Android (armeabi-v7a) | [flutter-tts-matcha-icefall-zh-en-armeabi-v7a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-matcha-icefall-zh-en-armeabi-v7a.apk) |
| Android (x86_64) | [flutter-tts-matcha-icefall-zh-en-x86_64.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-matcha-icefall-zh-en-x86_64.apk) |
| Linux (x64) | [flutter-tts-matcha-icefall-zh-en-linux-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-matcha-icefall-zh-en-linux-x64.zip) |
| macOS | [flutter-tts-matcha-icefall-zh-en-macos.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-matcha-icefall-zh-en-macos.zip) |
| Windows (x64) | [flutter-tts-matcha-icefall-zh-en-win-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-matcha-icefall-zh-en-win-x64.zip) |
| Web | [flutter-tts-matcha-icefall-zh-en-web.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-matcha-icefall-zh-en-web.zip) |

#### Kitten Nano v0.1 (English)

TTS model: [kitten-nano-en-v0_1-fp16](https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/kitten.html#kitten-nano-en-v0-1-fp16) — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kitten-nano-en-v0_1-fp16.tar.bz2)

| Platform | File |
|---|---|
| Android (arm64-v8a) | [flutter-tts-kitten-nano-en-v0_1-fp16-arm64-v8a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-kitten-nano-en-v0_1-fp16-arm64-v8a.apk) |
| Android (armeabi-v7a) | [flutter-tts-kitten-nano-en-v0_1-fp16-armeabi-v7a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-kitten-nano-en-v0_1-fp16-armeabi-v7a.apk) |
| Android (x86_64) | [flutter-tts-kitten-nano-en-v0_1-fp16-x86_64.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-kitten-nano-en-v0_1-fp16-x86_64.apk) |
| Linux (x64) | [flutter-tts-kitten-nano-en-v0_1-fp16-linux-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-kitten-nano-en-v0_1-fp16-linux-x64.zip) |
| macOS | [flutter-tts-kitten-nano-en-v0_1-fp16-macos.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-kitten-nano-en-v0_1-fp16-macos.zip) |
| Windows (x64) | [flutter-tts-kitten-nano-en-v0_1-fp16-win-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-kitten-nano-en-v0_1-fp16-win-x64.zip) |
| Web | [flutter-tts-kitten-nano-en-v0_1-fp16-web.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-kitten-nano-en-v0_1-fp16-web.zip) |

#### PocketTTS (multilingual)

TTS model: [sherpa-onnx-pocket-tts-int8-2026-01-26](https://k2-fsa.github.io/sherpa/onnx/tts/pocket.html#download-a-pre-trained-model) — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/sherpa-onnx-pocket-tts-int8-2026-01-26.tar.bz2)

| Platform | File |
|---|---|
| Android (arm64-v8a) | [flutter-tts-sherpa-onnx-pocket-tts-int8-2026-01-26-arm64-v8a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-sherpa-onnx-pocket-tts-int8-2026-01-26-arm64-v8a.apk) |
| Android (armeabi-v7a) | [flutter-tts-sherpa-onnx-pocket-tts-int8-2026-01-26-armeabi-v7a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-sherpa-onnx-pocket-tts-int8-2026-01-26-armeabi-v7a.apk) |
| Android (x86_64) | [flutter-tts-sherpa-onnx-pocket-tts-int8-2026-01-26-x86_64.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-sherpa-onnx-pocket-tts-int8-2026-01-26-x86_64.apk) |
| Linux (x64) | [flutter-tts-sherpa-onnx-pocket-tts-int8-2026-01-26-linux-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-sherpa-onnx-pocket-tts-int8-2026-01-26-linux-x64.zip) |
| macOS | [flutter-tts-sherpa-onnx-pocket-tts-int8-2026-01-26-macos.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-sherpa-onnx-pocket-tts-int8-2026-01-26-macos.zip) |
| Windows (x64) | [flutter-tts-sherpa-onnx-pocket-tts-int8-2026-01-26-win-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-sherpa-onnx-pocket-tts-int8-2026-01-26-win-x64.zip) |
| Web | [flutter-tts-sherpa-onnx-pocket-tts-int8-2026-01-26-web.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-sherpa-onnx-pocket-tts-int8-2026-01-26-web.zip) |

#### Supertonic 3 (multilingual)

TTS model: [sherpa-onnx-supertonic-3-tts-int8-2026-05-11](https://k2-fsa.github.io/sherpa/onnx/tts/supertonic.html#download-a-pre-trained-model) — [download](https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/sherpa-onnx-supertonic-3-tts-int8-2026-05-11.tar.bz2)

| Platform | File |
|---|---|
| Android (arm64-v8a) | [flutter-tts-sherpa-onnx-supertonic-3-tts-int8-2026-05-11-arm64-v8a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-sherpa-onnx-supertonic-3-tts-int8-2026-05-11-arm64-v8a.apk) |
| Android (armeabi-v7a) | [flutter-tts-sherpa-onnx-supertonic-3-tts-int8-2026-05-11-armeabi-v7a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-sherpa-onnx-supertonic-3-tts-int8-2026-05-11-armeabi-v7a.apk) |
| Android (x86_64) | [flutter-tts-sherpa-onnx-supertonic-3-tts-int8-2026-05-11-x86_64.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-sherpa-onnx-supertonic-3-tts-int8-2026-05-11-x86_64.apk) |
| Linux (x64) | [flutter-tts-sherpa-onnx-supertonic-3-tts-int8-2026-05-11-linux-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-sherpa-onnx-supertonic-3-tts-int8-2026-05-11-linux-x64.zip) |
| macOS | [flutter-tts-sherpa-onnx-supertonic-3-tts-int8-2026-05-11-macos.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-sherpa-onnx-supertonic-3-tts-int8-2026-05-11-macos.zip) |
| Windows (x64) | [flutter-tts-sherpa-onnx-supertonic-3-tts-int8-2026-05-11-win-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-sherpa-onnx-supertonic-3-tts-int8-2026-05-11-win-x64.zip) |
| Web | [flutter-tts-sherpa-onnx-supertonic-3-tts-int8-2026-05-11-web.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-tts-sherpa-onnx-supertonic-3-tts-int8-2026-05-11-web.zip) |

### Offline punctuation restoration

| Platform | File |
|---|---|
| Android (arm64-v8a) | [flutter-offline-punctuation-arm64-v8a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-offline-punctuation-arm64-v8a.apk) |
| Android (armeabi-v7a) | [flutter-offline-punctuation-armeabi-v7a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-offline-punctuation-armeabi-v7a.apk) |
| Android (x86_64) | [flutter-offline-punctuation-x86_64.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-offline-punctuation-x86_64.apk) |
| Linux (x64) | [flutter-offline-punctuation-linux-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-offline-punctuation-linux-x64.zip) |
| macOS | [flutter-offline-punctuation-macos.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-offline-punctuation-macos.zip) |
| Windows (x64) | [flutter-offline-punctuation-win-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-offline-punctuation-win-x64.zip) |
| Web | [flutter-offline-punctuation-web.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-offline-punctuation-web.zip) |

### Online punctuation restoration

| Platform | File |
|---|---|
| Android (arm64-v8a) | [flutter-online-punctuation-arm64-v8a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-online-punctuation-arm64-v8a.apk) |
| Android (armeabi-v7a) | [flutter-online-punctuation-armeabi-v7a.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-online-punctuation-armeabi-v7a.apk) |
| Android (x86_64) | [flutter-online-punctuation-x86_64.apk](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-online-punctuation-x86_64.apk) |
| Linux (x64) | [flutter-online-punctuation-linux-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-online-punctuation-linux-x64.zip) |
| macOS | [flutter-online-punctuation-macos.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-online-punctuation-macos.zip) |
| Windows (x64) | [flutter-online-punctuation-win-x64.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-online-punctuation-win-x64.zip) |
| Web | [flutter-online-punctuation-web.zip](https://github.com/k2-fsa/sherpa-onnx/releases/download/flutter/flutter-online-punctuation-web.zip) |

## Web demos

Try the following demos directly in your browser:

| Demo | URL |
|---|---|
| VAD from file | https://modelscope.cn/studios/csukuangfj/wasm-vad-from-file |
| VAD from microphone | https://modelscope.cn/studios/csukuangfj/wasm-vad-from-microphone |
| Offline punctuation restoration | https://modelscope.cn/studios/csukuangfj/wasm-offline-punctuation |
| Online punctuation restoration | https://modelscope.cn/studios/csukuangfj/wasm-online-punctuation |

## Flutter source code

| Functions | URL | Supported Platforms|
|---|---|---|
|Hello world (version info)| [Address](https://github.com/k2-fsa/sherpa-onnx/tree/master/flutter-examples/hello_world)| Android, iOS, Linux, macOS, Windows, **Web**|
|Streaming speech recognition| [Address](https://github.com/k2-fsa/sherpa-onnx/tree/master/flutter-examples/streaming_asr)| Android, iOS, Linux, macOS, Windows|
|Non-streaming VAD + speech recognition| [Address](https://github.com/k2-fsa/sherpa-onnx/tree/master/flutter-examples/non_streaming_vad_asr)| Android, iOS, Linux, macOS, Windows|
|Text to speech| [Address](https://github.com/k2-fsa/sherpa-onnx/tree/master/flutter-examples/tts)| Android, iOS, Linux, macOS, Windows, **Web**|
|VAD from file| [Address](https://github.com/k2-fsa/sherpa-onnx/tree/master/flutter-examples/vad-from-file)| Android, iOS, Linux, macOS, Windows, **Web**|
|VAD + ASR from file| [Address](https://github.com/k2-fsa/sherpa-onnx/tree/master/flutter-examples/vad-non-streaming-asr-from-file)| Android, iOS, Linux, macOS, Windows, **Web**|
|VAD + ASR from microphone| [Address](https://github.com/k2-fsa/sherpa-onnx/tree/master/flutter-examples/vad-non-streaming-asr-from-microphone)| Android, iOS, Linux, macOS, Windows, **Web**|
|VAD from microphone| [Address](https://github.com/k2-fsa/sherpa-onnx/tree/master/flutter-examples/vad-from-microphone)| Android, iOS, Linux, macOS, Windows, **Web**|
|Offline punctuation restoration| [Address](https://github.com/k2-fsa/sherpa-onnx/tree/master/flutter-examples/offline-punctuation)| Android, iOS, Linux, macOS, Windows, **Web**|
|Online punctuation restoration| [Address](https://github.com/k2-fsa/sherpa-onnx/tree/master/flutter-examples/online-punctuation)| Android, iOS, Linux, macOS, Windows, **Web**|

## Pure dart-examples

Hint: All of the following functions can be used in Flutter, even if some of them are only provided in pure dart api examples.

| Functions | URL | Supported Platforms|
|---|---|---|
|Streaming speech recognition| [Address](https://github.com/k2-fsa/sherpa-onnx/tree/master/dart-api-examples/streaming-asr)| macOS, Windows, Linux|
|Non-Streaming speech recognition| [Address](https://github.com/k2-fsa/sherpa-onnx/tree/master/dart-api-examples/non-streaming-asr)| macOS, Windows, Linux|
|Text to speech| [Address](https://github.com/k2-fsa/sherpa-onnx/tree/master/dart-api-examples/tts)| macOS, Windows, Linux|
|Voice activity detection (VAD)| [Address](https://github.com/k2-fsa/sherpa-onnx/tree/master/dart-api-examples/vad)| macOS, Windows, Linux|
|VAD with non-streaming speech recognition| [Address](https://github.com/k2-fsa/sherpa-onnx/tree/master/dart-api-examples/vad-with-non-streaming-asr)| macOS, Windows, Linux|
|Speaker identification and verification| [Address](https://github.com/k2-fsa/sherpa-onnx/tree/master/dart-api-examples/speaker-identification)| macOS, Windows, Linux|
|Speaker diarization| [Address](https://github.com/k2-fsa/sherpa-onnx/tree/master/dart-api-examples/speaker-diarization)| macOS, Windows, Linux|
|Audio tagging| [Address](https://github.com/k2-fsa/sherpa-onnx/tree/master/dart-api-examples/audio-tagging)| macOS, Windows, Linux|
|Keyword spotter| [Address](https://github.com/k2-fsa/sherpa-onnx/tree/master/dart-api-examples/keyword-spotter)| macOS, Windows, Linux|
|Spoken language identification| [Address](https://github.com/k2-fsa/sherpa-onnx/tree/master/dart-api-examples/spoken-language-identification)| macOS, Windows, Linux|
|Add punctuations| [Address](https://github.com/k2-fsa/sherpa-onnx/tree/master/dart-api-examples/add-punctuations)| macOS, Windows, Linux|
|Speech enhancement (GTCRN)| [Address](https://github.com/k2-fsa/sherpa-onnx/tree/master/dart-api-examples/speech-enhancement-gtcrn)| macOS, Windows, Linux|
|Speech enhancement (DPDFNet)| [Address](https://github.com/k2-fsa/sherpa-onnx/tree/master/dart-api-examples/speech-enhancement-dpdfnet)| macOS, Windows, Linux|
|Streaming speech enhancement (GTCRN)| [Address](https://github.com/k2-fsa/sherpa-onnx/tree/master/dart-api-examples/streaming-speech-enhancement-gtcrn)| macOS, Windows, Linux|
|Streaming speech enhancement (DPDFNet)| [Address](https://github.com/k2-fsa/sherpa-onnx/tree/master/dart-api-examples/streaming-speech-enhancement-dpdfnet)| macOS, Windows, Linux|
|Speech enhancement (VoxLock)| [Address](https://github.com/k2-fsa/sherpa-onnx/tree/master/dart-api-examples/speech-enhancement-voxlock)| macOS, Windows, Linux|
|Speech enhancement (VoxLock with a voice sample)| [Address](https://github.com/k2-fsa/sherpa-onnx/tree/master/dart-api-examples/speech-enhancement-voxlock-with-voice-sample)| macOS, Windows, Linux|
|Streaming speech enhancement (VoxLock)| [Address](https://github.com/k2-fsa/sherpa-onnx/tree/master/dart-api-examples/streaming-speech-enhancement-voxlock)| macOS, Windows, Linux|
|Streaming speech enhancement (VoxLock with a voice sample)| [Address](https://github.com/k2-fsa/sherpa-onnx/tree/master/dart-api-examples/streaming-speech-enhancement-voxlock-with-voice-sample)| macOS, Windows, Linux|
