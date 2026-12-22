---
license: other
license_name: voxnexus-mt-community-1.0
license_link: https://huggingface.co/voxnexusai/VoxNexus-MT-0.6B/blob/main/LICENSE
library_name: onnxruntime
pipeline_tag: translation
tags:
  - sherpa-onnx
  - machine-translation
  - multilingual
  - encoder-decoder
  - t5gemma2
  - fp32
  - int8
  - int4
---

# VoxNexus MT 0.6B ONNX export

## License and redistribution

These ONNX files contain VoxNexus MT model weights. They are **not licensed
under sherpa-onnx's Apache-2.0 software license**. The original model is
[voxnexusai/VoxNexus-MT-0.6B](https://huggingface.co/voxnexusai/VoxNexus-MT-0.6B)
and is governed by the [VoxNexus MT Community License 1.0](https://huggingface.co/voxnexusai/VoxNexus-MT-0.6B/blob/main/LICENSE)
and Google's [Gemma Terms of Use](https://ai.google.dev/gemma/terms), including
the Gemma Prohibited Use Policy. Both terms apply to these converted FP32, INT8,
and INT4 model weights.

Redistribution must include copies of the VoxNexus license and Gemma Terms and
retain the upstream `NOTICE`, with only the derivative-model notice added. The
license allows evaluation and non-commercial personal, academic, and research
use without registration. Commercial use by an organization with annual revenue
up to USD 1,000,000 requires registration before first use; organizations above
that threshold need an Enterprise License. Commercial products and services
must display **“Powered by VoxNexus”** as specified by the license. Recipients
must be told about these conditions. Review the included `LICENSE`,
`GEMMA_TERMS`, and `NOTICE` before using or redistributing the weights.

## Source and model variants

The source checkpoint is [voxnexusai/VoxNexus-MT-0.6B](https://huggingface.co/voxnexusai/VoxNexus-MT-0.6B).
The workflow downloads its original `README.md` into the checkpoint directory
and publishes it as `original-README.md` in each model package. The README in
each package is this export documentation.

This directory converts `voxnexusai/VoxNexus-MT-0.6B` into dynamic-batch
encoder and decoder ONNX graphs with explicit KV caches. Each precision uses
`encoder.onnx` and `decoder.onnx` with one adjacent `shared_weights.data` file.
Identical initializers are stored once and referenced by both graphs. It creates
FP32, INT8, and blockwise INT4 variants. The model
supports the 33 language and script variants listed by the upstream model card.
