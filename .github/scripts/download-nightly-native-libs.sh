#!/usr/bin/env bash

# Extract a matching general-purpose nightly native package into an install
# directory used by a CI consumer. Android and macOS XCFrameworks use their
# own layouts and are handled by their platform-specific workflow steps.
set -euo pipefail

if [[ "$#" -ne 2 ]]; then
  echo "Usage: $0 <linux-x64|macos-x64|macos-arm64|windows-x64> <install-directory>" >&2
  exit 2
fi

target="$1"
install_dir="$2"
archive="sherpa-onnx-nightly-${target}-shared.tar.bz2"
package="sherpa-onnx-nightly-${target}-shared"
temp_dir="$(mktemp -d)"
trap 'rm -rf "$temp_dir"' EXIT

curl --fail --location --retry 4 --output "$temp_dir/$archive" \
  "https://github.com/k2-fsa/sherpa-onnx/releases/download/nightly/$archive"
tar xjf "$temp_dir/$archive" -C "$temp_dir"
rm -rf "$install_dir"
mkdir -p "$install_dir"
cp -av "$temp_dir/$package/." "$install_dir/"
