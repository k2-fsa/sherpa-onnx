#!/usr/bin/env bash
#
# Usage:
#   ./run.sh urd-script_arabic
#
# It exports the MMS TTS model for the given language code to
# ./vits-mms-<language>/
# See https://huggingface.co/facebook/mms-tts/tree/main/models
# for the available language codes.

set -ex

language=$1
if [ -z "$language" ]; then
  echo "Usage: $0 <language-code>, e.g., $0 urd-script_arabic"
  exit 1
fi

if [ ! -f MMS/.done ]; then
  rm -rf MMS
  GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/spaces/mms-meta/MMS
  pushd MMS/vits/monotonic_align
  python3 setup.py build
  cp build/lib*/vits/monotonic_align/core*.so .
  sed -i.bak s/.monotonic_align.core/.core/g ./__init__.py
  popd
  touch MMS/.done
fi

export PYTHONPATH=$PWD/MMS:$PWD/MMS/vits:$PYTHONPATH

d=vits-mms-$language
mkdir -p $d
pushd $d

for f in G_100000.pth config.json vocab.txt; do
  if [ ! -f $f ]; then
    if ! curl -SL --fail -o $f.tmp https://huggingface.co/facebook/mms-tts/resolve/main/models/$language/$f; then
      rm -f $f.tmp
      exit 1
    fi
    mv $f.tmp $f
  fi
done

python3 ../export-onnx.py --language $language

cat >README.md <<EOF
# Introduction

This model is converted from
https://huggingface.co/facebook/mms-tts/resolve/main/models/$language/G_100000.pth

Please see
https://huggingface.co/facebook/mms-tts/tree/main/models/$language
for more details.
EOF

rm G_100000.pth vocab.txt
popd

ls -lh $d
