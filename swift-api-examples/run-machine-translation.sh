#!/usr/bin/env bash

set -ex

source ./setup.sh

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

if [ ! -e ./machine-translation ] || [ "$sherpa_onnx_library" -nt ./machine-translation ]; then
  swiftc \
    "${sherpa_onnx_link_flags[@]}" \
    -I "$sherpa_onnx_install_dir/include" \
    -import-objc-header ./SherpaOnnx-Bridging-Header.h \
    ./machine-translation.swift ./SherpaOnnx.swift \
    -L "$sherpa_onnx_install_dir/lib" \
    -l sherpa-onnx-c-api \
    -l onnxruntime \
    -o ./machine-translation
else
  echo "./machine-translation exists - skip building"
fi

./machine-translation
