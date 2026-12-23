#!/usr/bin/env bash

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

binary="${1:-${EXE:-./build/bin/sherpa-onnx-offline-machine-translation}}"
repo_url=https://github.com/k2-fsa/sherpa-onnx/releases/download/mt-models/sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
repo=sherpa-onnx-voxnexus-mt-0.6b-int4
languages=(en zh de fr ja)

source_text_for_language() {
  case "$1" in
    en)
      echo 'Ask not what your country can do for you—ask what you can do for your country.'
      ;;
    zh)
      echo '不要问你的国家能为你做些什么——而要问你能为你的国家做些什么。'
      ;;
    de)
      echo 'Frage nicht, was dein Land für dich tun kann – frage, was du für dein Land tun kannst.'
      ;;
    fr)
      echo 'Ne demandez pas ce que votre pays peut faire pour vous — demandez ce que vous pouvez faire pour votre pays.'
      ;;
    ja)
      echo '国があなたのために何をしてくれるかを問うのではなく、あなたが国のために何ができるかを問うてください。'
      ;;
    *)
      echo "Unsupported test language: $1" >&2
      return 1
      ;;
  esac
}

echo "EXE is $binary"
which "$binary"
download_and_extract "$repo_url"

for source_language in "${languages[@]}"; do
  for target_language in "${languages[@]}"; do
    if [[ "$source_language" == "$target_language" ]]; then
      continue
    fi

    output_file="$(mktemp)"
    error_file="$(mktemp)"

    source_text="$(source_text_for_language "$source_language")"
    printf '\n===== %s -> %s =====\n' "$source_language" "$target_language"
    if "$binary" \
      "--voxnexus-mt-encoder=$repo/encoder.onnx" \
      "--voxnexus-mt-decoder=$repo/decoder.onnx" \
      "--voxnexus-mt-tokenizer=$repo/tokenizer.json" \
      "--source-language=$source_language" \
      "--target-language=$target_language" \
      "--text=$source_text" \
      >"$output_file" 2>"$error_file"; then
      status=0
    else
      status=$?
    fi

    cat "$output_file"
    cat "$error_file"

    if [[ $status -ne 0 ]]; then
      echo "Translation command failed for $source_language -> $target_language with exit status $status" >&2
      rm -f "$output_file" "$error_file"
      exit "$status"
    fi

    if ! grep -Fq 'Complete: true' "$error_file"; then
      echo "Translation did not complete for $source_language -> $target_language" >&2
      rm -f "$output_file" "$error_file"
      exit 1
    fi

    if grep -Fq 'Translation error:' "$error_file"; then
      echo "Translation returned an error for $source_language -> $target_language" >&2
      rm -f "$output_file" "$error_file"
      exit 1
    fi

    if ! grep -Eq '^Target: .+' "$output_file"; then
      echo "Translation produced no target text for $source_language -> $target_language" >&2
      rm -f "$output_file" "$error_file"
      exit 1
    fi

    rm -f "$output_file" "$error_file"
  done
done
