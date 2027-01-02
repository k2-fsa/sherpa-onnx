#!/usr/bin/env bash
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

set -e

if [ ! -f ./sherpa-onnx-conformer-zh-stateless2-2023-05-23/tokens.txt ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-conformer-zh-stateless2-2023-05-23.tar.bz2
  tar xvf sherpa-onnx-conformer-zh-stateless2-2023-05-23.tar.bz2
  rm sherpa-onnx-conformer-zh-stateless2-2023-05-23.tar.bz2
fi

if [ ! -f hotwords_cn.txt ]; then
  cat > hotwords_cn.txt <<EOF
朱丽楠
EOF
fi

"$repo_root/.github/scripts/java/run-example.sh" NonStreamingDecodeFileTransducerHotwords
