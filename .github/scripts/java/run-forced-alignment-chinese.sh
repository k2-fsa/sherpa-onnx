#!/usr/bin/env bash
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

set -e

if [ ! -d ./zh-aishell3-pinyin ]; then
  curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/fa-models/zh-aishell3-pinyin.tar.bz2
  tar xvf zh-aishell3-pinyin.tar.bz2
  rm zh-aishell3-pinyin.tar.bz2
fi

"$repo_root/.github/scripts/java/run-example.sh" ForcedAlignmentChinese

mkdir -p ForcedAlignmentChinese
mv zh.TextGrid ForcedAlignmentChinese/
cp zh-aishell3-pinyin/zh.wav ForcedAlignmentChinese/
