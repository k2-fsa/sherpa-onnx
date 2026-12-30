#!/usr/bin/env bash
set -ex

# Model download: https://github.com/k2-fsa/sherpa-onnx/releases/tag/mt-models
#
# The VoxNexus MT weights are not covered by sherpa-onnx's Apache-2.0 license.
# They are governed by the VoxNexus MT Community License 1.0
# (https://huggingface.co/voxnexusai/VoxNexus-MT-0.6B/blob/main/LICENSE) and
# Google's Gemma Terms of Use (https://ai.google.dev/gemma/terms). Read the
# LICENSE, GEMMA_TERMS, and NOTICE files in the extracted package before you
# use or redistribute the model. Keep the package together, because the encoder
# and decoder read shared_weights.data from the same directory.
repo=sherpa-onnx-voxnexus-mt-0.6b-int4
if [ ! -f ./$repo/encoder.onnx ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/mt-models/$repo.tar.bz2
  tar xvf $repo.tar.bz2
  rm $repo.tar.bz2
  ls -lh $repo
fi

cargo run --example offline_machine_translation -- \
  --encoder ./$repo/encoder.onnx \
  --decoder ./$repo/decoder.onnx \
  --tokenizer ./$repo/tokenizer.json \
  --source-language en \
  --target-language zh,de \
  --num-threads 1 \
  --provider cpu
