# Introduction

This folder contains scripts for converting models from
https://github.com/salute-developers/GigaAM
to sherpa-onnx.

These models recognize Russian speech. GigaAM-v4 also recognizes English.
For the 640 ms streaming RNN-T export and Python ONNX Runtime example, see
[v4-streaming](v4-streaming/). The
[streaming release workflow](../../../.github/workflows/export-giga-am-v4-streaming-to-onnx.yaml)
builds and publishes the streaming package.

Please see the license of the models at
https://github.com/salute-developers/GigaAM/blob/main/LICENSE
