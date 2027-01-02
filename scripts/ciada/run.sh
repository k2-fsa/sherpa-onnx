#!/usr/bin/env bash
# Export the models of the Python package ciada and make
# ciada-v0.3.1.tar.bz2 for the release fa-models.

set -euo pipefail

cd "$(dirname "$0")"

version=0.3.1
d=ciada-v$version

pip install ciada==$version onnx==1.17.0

rm -rf $d $d.tar.bz2
python3 ./export.py --out-dir ./$d
cp -v README-package.md $d/README.md
python3 - $d <<'PYTHON'
import shutil
import sys
from importlib.metadata import files

for f in files("ciada"):
    if f.name in ("LICENSE", "NOTICE"):
        shutil.copyfile(f.locate(), f"{sys.argv[1]}/{f.name}")
PYTHON

# The English lexicon and the test wav
mfa=english-mfa-v3.1.0
curl -SL --fail --retry 5 -o $mfa.tar.bz2 \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/fa-models/$mfa.tar.bz2
tar xf $mfa.tar.bz2
cp -v $mfa/lexicon.txt $d/lexicon-en.txt
cp -v $mfa/en.wav $d/
rm -rf $mfa $mfa.tar.bz2

ls -lh $d
test -s $d/LICENSE
test -s $d/NOTICE

tar cjvf $d.tar.bz2 $d
ls -lh $d.tar.bz2
