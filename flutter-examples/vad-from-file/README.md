# vad-from-file

This example demonstrates how to use Voice Activity Detection (VAD) from a file in Flutter with sherpa-onnx.

It supports [Silero VAD v4](https://k2-fsa.github.io/sherpa/onnx/vad/silero-vad.html), [TEN VAD](https://k2-fsa.github.io/sherpa/onnx/vad/ten-vad.html), and [FireRed VAD](https://k2-fsa.github.io/sherpa/onnx/vad/firered-vad.html).

It works on the following platforms:

  - Android
  - iOS
  - Linux
  - macOS (both arm64 and x86_64 are supported)
  - Windows
  - Web

## Features

- Configurable VAD parameters (threshold, min silence, min speech, max speech)
- Progress bar showing processing status
- Displays elapsed time, audio duration, and RTF after processing
- Click a segment to play it back

## How to build

### 1. Download the model

```bash
cd flutter-examples/vad-from-file/assets
wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
cd ..

./generate-asset-list.py
```

Note: `generate-asset-list.py` is a symlink to `../tts/generate-asset-list.py`.

To use TEN VAD or FireRed VAD, download `ten-vad.onnx` or `fire_red_vad.onnx` from the [asr-models release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models), then select the model using the Dart define below.

You can select a model for a build without editing the source by adding `--dart-define=VAD_MODEL_INDEX=1` for TEN VAD or `--dart-define=VAD_MODEL_INDEX=2` for FireRed VAD to the `flutter build` command. Silero VAD is the default (`0`).

### 2. Build the APP

  - For Linux

Install `libmpv-dev` first (required by the `media_kit` audio/video player):

```bash
sudo apt-get install -y libmpv-dev
flutter build linux
```

  - For macOS

```bash
flutter build macos
```

  - For Windows

```bash
flutter build windows
```

  - For Android

```bash
flutter build apk --split-per-abi --target-platform android-arm64
```

  - For web

```bash
flutter run -d chrome
```

  - For iOS

Connect your iPhone, then:

```bash
flutter devices
flutter run -d <device-id> --release
```
