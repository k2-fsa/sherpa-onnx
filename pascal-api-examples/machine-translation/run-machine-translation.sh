#!/usr/bin/env bash

set -ex

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
SHERPA_ONNX_DIR=$(cd $SCRIPT_DIR/../.. && pwd)

echo "SHERPA_ONNX_DIR: $SHERPA_ONNX_DIR"

if [[ ! -f ../../build/install/lib/libsherpa-onnx-c-api.dylib  && ! -f ../../build/install/lib/libsherpa-onnx-c-api.so && ! -f ../../build/install/lib/sherpa-onnx-c-api.dll ]]; then
  mkdir -p ../../build
  pushd ../../build
  cmake \
    -DCMAKE_INSTALL_PREFIX=./install \
    -DSHERPA_ONNX_ENABLE_PYTHON=OFF \
    -DSHERPA_ONNX_ENABLE_TESTS=OFF \
    -DSHERPA_ONNX_ENABLE_CHECK=OFF \
    -DBUILD_SHARED_LIBS=ON \
    -DSHERPA_ONNX_ENABLE_PORTAUDIO=OFF \
    ..

  cmake --build . --target install --config Release
  popd
fi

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

fpc \
  -dSHERPA_ONNX_USE_SHARED_LIBS \
  -Fu$SHERPA_ONNX_DIR/sherpa-onnx/pascal-api \
  -Fl$SHERPA_ONNX_DIR/build/install/lib \
  ./machine_translation.pas

export LD_LIBRARY_PATH=$SHERPA_ONNX_DIR/build/install/lib:$LD_LIBRARY_PATH
export DYLD_LIBRARY_PATH=$SHERPA_ONNX_DIR/build/install/lib:$DYLD_LIBRARY_PATH

./machine_translation
