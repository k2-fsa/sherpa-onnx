# Introduction

This folder contains scripts for building Android APKs.

For the forced-alignment app (`generate-forced-alignment-apk-script.py` +
`build-apk-forced-alignment.sh.in`), see
[../mfa/android.md](../mfa/android.md) for a description of the produced APKs.

Vosk demos use `generate-asr-apk-script.py` (streaming) and
`generate-vad-asr-apk-script.py` (VAD + offline ASR, including simulated streaming).
`vosk_models.py` lists the published ONNX ZIP variants smaller than 100 MB
(download size, not extracted size or final APK size). Each model variant gets
its own APK for each ABI, with the full model name in the APK filename.
The generators select online model type 34 or offline type 63 and substitute
the model directory. The apps copy the complete bundled directory into internal
storage and load it without an AssetManager. Run the `apk-asr`, `apk-vad-asr`,
and `apk-vad-asr-simulated-streaming` workflows to build them.
