#!/usr/bin/env bash

base_url=https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models

download() {
  local url="$1"
  local output="$2"
  if [ ! -s "$output" ]; then
    (
      local tmp
      tmp=$(mktemp "${output}.tmp.XXXXXX")
      trap 'rm -f "$tmp"' EXIT
      curl -fSL -o "$tmp" "$url"
      test -s "$tmp"
      mv "$tmp" "$output"
    )
  fi
}
