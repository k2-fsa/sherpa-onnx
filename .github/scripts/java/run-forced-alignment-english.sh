#!/usr/bin/env bash
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

set -e

if [ ! -d ./english-mfa-v3.1.0 ]; then
  curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/fa-models/english-mfa-v3.1.0.tar.bz2
  tar xvf english-mfa-v3.1.0.tar.bz2
  rm english-mfa-v3.1.0.tar.bz2
fi

"$repo_root/.github/scripts/java/run-example.sh" ForcedAlignmentEnglish

mkdir -p ForcedAlignmentEnglish
mv en.TextGrid ForcedAlignmentEnglish/
cp english-mfa-v3.1.0/en.wav ForcedAlignmentEnglish/
