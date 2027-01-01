# Machine translation

This example shows how to use the Dart API to translate text offline with
VoxNexus-MT. It prints each translated chunk, then the complete translation,
and reuses one stream for a second target language.

## Usage

```bash
./run.sh
```

`run.sh` downloads the INT4 model from the
[mt-models](https://github.com/k2-fsa/sherpa-onnx/releases/tag/mt-models)
release if it is missing. Keep the files of the package together: the encoder
and the decoder load `shared_weights.data` from the same directory.

## License of the model

The model weights are not covered by the Apache-2.0 license of sherpa-onnx.
They are subject to the
[VoxNexus MT Community License 1.0](https://huggingface.co/voxnexusai/VoxNexus-MT-0.6B/blob/main/LICENSE)
and to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms). Read
`LICENSE`, `GEMMA_TERMS`, and `NOTICE` in the model directory before you use or
redistribute the model.
