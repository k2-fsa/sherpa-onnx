#!/usr/bin/env bash

# Select nightly native libraries only when their recorded native source
# fingerprint matches this checkout. The optional workflow input can force
# nightly libraries even when the fingerprints differ.
#
# The fingerprint covers tracked files under sherpa-onnx/csrc/, sherpa-onnx/jni/,
# sherpa-onnx/c-api/, sherpa-onnx/python/, scripts/wheel/, cmake/, and
# toolchains/, plus top-level build-*.sh scripts, CMakeLists.txt files,
# setup.py, README.md, and LICENSE. sherpa-onnx/csrc/version.cc is excluded
# because new-release.sh updates it on every commit.
# The nightly workflow saves the fingerprint as
# the sherpa-onnx-nightly-native-source.sha256 asset on the nightly release.
#
# CI uses nightly libraries when the current checkout's fingerprint matches
# the asset. If the asset is missing or differs, CI builds native libraries
# locally. This comparison works from any branch because it compares source
# content, not commit ancestry or timestamps. Set FORCE_NIGHTLY=true to force
# using nightly libraries regardless of the comparison.
#
# Usage in a workflow step:
#   env:
#     FORCE_NIGHTLY: ${{ inputs.use_nightly }}
#     ALLOW_NIGHTLY: false  # if this build variant has no matching archive
#   run: bash .github/scripts/select-nightly-native-libs.sh
#
# The selector writes use_nightly=true|false to GITHUB_OUTPUT.
# To print the current fingerprint locally:
#   bash .github/scripts/select-nightly-native-libs.sh --print-fingerprint

set -euo pipefail

fingerprint_file="sherpa-onnx-nightly-native-source.sha256"
fingerprint_url="${NIGHTLY_FINGERPRINT_URL:-https://github.com/k2-fsa/sherpa-onnx/releases/download/nightly/$fingerprint_file}"

native_source_fingerprint() {
  local path
  local manifest=""

  while IFS= read -r path; do
    if [[ "$path" == "sherpa-onnx/csrc/version.cc" ]]; then
      continue
    fi

    manifest+="$(git rev-parse "HEAD:$path")  $path"$'\n'
  done < <(
    git ls-files -- \
      'CMakeLists.txt' \
      'cmake/**' \
      'toolchains/**' \
      'sherpa-onnx/csrc/**' \
      'sherpa-onnx/jni/**' \
      'sherpa-onnx/c-api/**' \
      'sherpa-onnx/python/**' \
      'scripts/wheel/**' \
      'setup.py' \
      'README.md' \
      'LICENSE' \
      'build-*.sh'
  )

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

if [[ "${ALLOW_NIGHTLY:-true}" != "true" ]]; then
  use_nightly=false
  download_status="nightly libraries are unavailable for this build variant"
elif [[ "${FORCE_NIGHTLY:-false}" == "true" ]]; then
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

if [[ "${ALLOW_NIGHTLY:-true}" == "true" && "${FORCE_NIGHTLY:-false}" != "true" ]]; then
  use_nightly="$source_matches"
fi

echo "Local native source fingerprint: $local_fingerprint"
echo "Nightly native source fingerprint: ${nightly_fingerprint:-unavailable}"
echo "Nightly selection: $use_nightly ($download_status)"
echo "use_nightly=$use_nightly" >> "$GITHUB_OUTPUT"
