# Introduction

This example shows how to use the Dart API from sherpa-onnx for offline
machine translation with the VoxNexus MT 0.6B model.

| File | Description |
|------|-------------|
|[./bin/machine_translation.dart](./bin/machine_translation.dart)| Translate one English text into several target languages with a single translator and a single reused stream. See [./run-machine-translation.sh](./run-machine-translation.sh) |

The example creates one translator, creates one stream, and reuses the stream
for every target language. For each request it sets the source text, sets the
`source_language` and `target_language` stream options, translates, and prints
each decoded chunk from the callback, the combined translation, the completion
status, and token and timing information.

`--cancel-after-first-chunk true` returns `false` from the chunk callback after
the first chunk. The C API stops translating when the callback returns zero, so
the result then reports `Cancelled: true` and `Complete: false`. The CI job
runs the example both ways to check that the callback really controls the
translation.

## Model and license

Download the INT4 package from the
[mt-models release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/mt-models):

```bash
curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/mt-models/sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
tar xvf sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
rm sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
```

Keep the extracted files together: the encoder and decoder read
`shared_weights.data` from the directory that holds them.

The model weights are not covered by sherpa-onnx's Apache-2.0 license. They are
governed by the
[VoxNexus MT Community License 1.0](https://huggingface.co/voxnexusai/VoxNexus-MT-0.6B/blob/main/LICENSE)
and Google's [Gemma Terms of Use](https://ai.google.dev/gemma/terms). Read the
`LICENSE`, `GEMMA_TERMS`, and `NOTICE` files included in the model package
before you use or redistribute the model.

## Run it

```bash
./run-machine-translation.sh
```

The script downloads the model, runs `dart pub get`, and starts the example.
Pass extra arguments after the script name, for example:

```bash
./run-machine-translation.sh --target-language zh --max-new-tokens 256
```
