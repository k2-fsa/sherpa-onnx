#!/usr/bin/env bash

# APK builds use the nightly Android shared libraries when the caller's
# fingerprint check selected them. Otherwise, build each requested ABI locally.
set -euo pipefail

if [[ "$#" -eq 0 ]]; then
  echo "Usage: $0 build-android-<abi>.sh [...]" >&2
  exit 2
fi

if [[ "${USE_NIGHTLY:-false}" != "true" ]]; then
  for build_script in "$@"; do
    "./$build_script"
  done
  exit 0
fi

for build_script in "$@"; do
  case "$build_script" in
    build-android-arm64-v8a.sh)
      abi=arm64-v8a
      ;;
    build-android-armv7-eabi.sh)
      abi=armeabi-v7a
      ;;
    build-android-x86-64.sh)
      abi=x86_64
      ;;
    build-android-x86.sh)
      abi=x86
      ;;
    *)
      echo "Unsupported Android build script: $build_script" >&2
      exit 2
      ;;
  esac

  archive="sherpa-onnx-nightly-android-${abi}-shared.tar.bz2"
  package="sherpa-onnx-nightly-android-${abi}-shared"
  temp_dir="$(mktemp -d)"
  trap 'rm -rf "$temp_dir"' EXIT

  curl --fail --location --retry 4 --output "$temp_dir/$archive" \
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/nightly/$archive"
  tar xjf "$temp_dir/$archive" -C "$temp_dir"

  build_dir="${build_script%.sh}"
  mkdir -p "$build_dir/install/lib"
  cp -av "$temp_dir/$package/jniLibs/$abi/." "$build_dir/install/lib/"
  rm -rf "$temp_dir"
  trap - EXIT
done
