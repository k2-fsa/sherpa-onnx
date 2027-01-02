#!/usr/bin/env bash

set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source_dir=$(mktemp -d)
trap 'rm -rf "$source_dir"' EXIT

revision=8e89ae2a718ee4bb893c67d67657e520e6112faf
base_url=https://huggingface.co/KittenML/kitten-tts-2-mini/resolve/$revision

download() {
  curl -fSL --retry 3 "$base_url/$1" -o "$source_dir/$1"
}

download config.json
download vocab.json
download kitten_tts_2_mini.onnx
download kitten_tts_2_mini_int4.onnx

voices=$(python3 -c '
import json
import sys

with open(sys.argv[1], encoding="utf-8") as f:
    config = json.load(f)
for name in sorted({language["voices"] for language in config["languages"].values()}):
    print(name)
' "$source_dir/config.json")
while IFS= read -r voice_file; do
  download "$voice_file"
done <<< "$voices"

python3 "$script_dir/test.py" "$source_dir" -v

for weights in int8 int4; do
  d=kitten-mini-v2-$weights
  python3 "$script_dir/export.py" "$source_dir" "$d" --weights "$weights"
  cp -v "$script_dir/../../../LICENSE" "$d/LICENSE"
  cp -v "$script_dir/../README.md" "$d/README.md"
  tar cjfv "$d.tar.bz2" "$d"
  ls -lh "$d.tar.bz2"
done
