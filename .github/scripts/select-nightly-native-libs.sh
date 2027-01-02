#!/usr/bin/env bash

# Select the nightly native libraries only when their recorded native source
# fingerprint matches this checkout. The optional workflow input can force the
# nightly libraries even when the fingerprints differ.

set -euo pipefail

fingerprint_file="sherpa-onnx-nightly-native-source.sha256"
fingerprint_url="${NIGHTLY_FINGERPRINT_URL:-https://github.com/k2-fsa/sherpa-onnx/releases/download/nightly/$fingerprint_file}"

native_source_fingerprint() {
  local path
  local manifest=""

  for path in \
    CMakeLists.txt \
    cmake \
    toolchains \
    sherpa-onnx/csrc \
    sherpa-onnx/jni \
    sherpa-onnx/c-api; do
    manifest+="$(git rev-parse "HEAD:$path")  $path"$'\n'
  done

  while IFS= read -r path; do
    manifest+="$(git rev-parse "HEAD:$path")  $path"$'\n'
  done < <(git ls-files --cached -- 'build-*.sh')

  printf '%s' "$manifest" | git hash-object --stdin
}

if [[ "${1:-}" == "--print-fingerprint" ]]; then
  native_source_fingerprint
  exit 0
fi

if [[ -z "${GITHUB_OUTPUT:-}" ]]; then
  echo "GITHUB_OUTPUT must be set when selecting the native library source." >&2
  exit 1
fi

local_fingerprint="$(native_source_fingerprint)"
nightly_fingerprint=""
download_status="unavailable"
source_matches=false

if [[ "${FORCE_NIGHTLY:-false}" == "true" ]]; then
  use_nightly=true
  download_status="forced by workflow input"
else
  fingerprint_path="$(mktemp)"
  if curl --fail --silent --show-error --location --retry 3 \
    --output "$fingerprint_path" "$fingerprint_url" 2>/dev/null; then
    nightly_fingerprint="$(tr -d '[:space:]' < "$fingerprint_path")"
    if [[ "$nightly_fingerprint" == "$local_fingerprint" ]]; then
      source_matches=true
      download_status="source fingerprints match"
    else
      download_status="source fingerprints differ"
    fi
  fi
fi

if [[ "${FORCE_NIGHTLY:-false}" != "true" ]]; then
  use_nightly="$source_matches"
fi

echo "Local native source fingerprint: $local_fingerprint"
echo "Nightly native source fingerprint: ${nightly_fingerprint:-unavailable}"
echo "Nightly selection: $use_nightly ($download_status)"
echo "use_nightly=$use_nightly" >> "$GITHUB_OUTPUT"
