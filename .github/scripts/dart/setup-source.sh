#!/usr/bin/env bash

set -ex
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../.."

cp scripts/dart/machine-translation-pubspec.yaml dart-api-examples/machine-translation/pubspec.yaml
cp scripts/dart/vad-pubspec.yaml dart-api-examples/vad/pubspec.yaml
cp scripts/dart/non-streaming-asr-pubspec.yaml dart-api-examples/non-streaming-asr/pubspec.yaml
cp scripts/dart/streaming-asr-pubspec.yaml dart-api-examples/streaming-asr/pubspec.yaml
cp scripts/dart/tts-pubspec.yaml dart-api-examples/tts/pubspec.yaml
cp scripts/dart/kws-pubspec.yaml dart-api-examples/keyword-spotter/pubspec.yaml
cp scripts/dart/vad-non-streaming-asr-pubspec.yaml dart-api-examples/vad-with-non-streaming-asr/pubspec.yaml
cp scripts/dart/audio-tagging-pubspec.yaml dart-api-examples/audio-tagging/pubspec.yaml
cp scripts/dart/add-punctuations-pubspec.yaml dart-api-examples/add-punctuations/pubspec.yaml
cp scripts/dart/speaker-id-pubspec.yaml dart-api-examples/speaker-identification/pubspec.yaml
cp scripts/dart/speaker-diarization-pubspec.yaml dart-api-examples/speaker-diarization/pubspec.yaml
cp scripts/dart/speech-enhancement-gtcrn-pubspec.yaml dart-api-examples/speech-enhancement-gtcrn/pubspec.yaml
cp scripts/dart/speech-enhancement-dpdfnet-pubspec.yaml dart-api-examples/speech-enhancement-dpdfnet/pubspec.yaml
cp scripts/dart/streaming-speech-enhancement-gtcrn-pubspec.yaml dart-api-examples/streaming-speech-enhancement-gtcrn/pubspec.yaml
cp scripts/dart/streaming-speech-enhancement-dpdfnet-pubspec.yaml dart-api-examples/streaming-speech-enhancement-dpdfnet/pubspec.yaml
cp scripts/dart/speech-enhancement-voxlock-pubspec.yaml dart-api-examples/speech-enhancement-voxlock/pubspec.yaml
cp scripts/dart/speech-enhancement-voxlock-with-voice-sample-pubspec.yaml dart-api-examples/speech-enhancement-voxlock-with-voice-sample/pubspec.yaml
cp scripts/dart/streaming-speech-enhancement-voxlock-pubspec.yaml dart-api-examples/streaming-speech-enhancement-voxlock/pubspec.yaml
cp scripts/dart/streaming-speech-enhancement-voxlock-with-voice-sample-pubspec.yaml dart-api-examples/streaming-speech-enhancement-voxlock-with-voice-sample/pubspec.yaml
cp scripts/dart/slid-pubspec.yaml dart-api-examples/spoken-language-identification/pubspec.yaml
cp scripts/dart/forced-alignment-english-pubspec.yaml dart-api-examples/forced-alignment-english/pubspec.yaml
cp scripts/dart/forced-alignment-chinese-pubspec.yaml dart-api-examples/forced-alignment-chinese/pubspec.yaml
cp scripts/dart/version-pubspec.yaml dart-api-examples/version/pubspec.yaml
cp scripts/dart/sherpa-onnx-pubspec.yaml flutter/sherpa_onnx/pubspec.yaml
