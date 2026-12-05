#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "Usage: $0 MODEL_DIR ASSET_DIR MODEL_NAME" >&2
  exit 2
fi

model_dir=$1
asset_dir=$2
model_name=$3
mkdir "$asset_dir"
for precision in fp32 int8; do
  archive="$model_name-$precision.tar.bz2"
  (cd "$model_dir/$precision" && sha256sum --check SHA256SUMS)
  COPYFILE_DISABLE=1 tar -cjf "$asset_dir/$archive" -C "$model_dir" "$precision"
  # GitHub requires each release asset to be smaller than 2 GiB.
  size=$(wc -c < "$asset_dir/$archive")
  if (( size >= 2147483648 )); then
    echo "$archive exceeds the GitHub release asset limit ($size bytes)" >&2
    exit 1
  fi
  echo "$archive: $((size)) bytes"
  (cd "$asset_dir" && sha256sum "$archive" > "$archive.SHA256SUMS")
done
