#!/usr/bin/env bash

# The Android build scripts call this file after setting BUILD_SHARED_LIBS.
# Keep runtime selection here so every ABI follows the same rules.
#
# Supported caller overrides:
#   SHERPA_ONNXRUNTIME_LIB_DIR       directory containing libonnxruntime.so/a
#   SHERPA_ONNXRUNTIME_INCLUDE_DIR   directory containing ONNX Runtime headers
#   SHERPA_ONNX_ONNXRUNTIME_ROOT     extracted shared Android package root
#
# The two directory overrides can be supplied independently. Missing values
# are filled from the shared package root or from the downloaded package. The
# final validation always checks both the directory and the library file.

prepare_android_onnxruntime_overrides() {
  local name

  for name in SHERPA_ONNXRUNTIME_LIB_DIR SHERPA_ONNXRUNTIME_INCLUDE_DIR \
    SHERPA_ONNX_ONNXRUNTIME_ROOT; do
    if [ -n "${!name:-}" ]; then
      if [ ! -d "${!name}" ]; then
        echo "Error: $name does not exist: ${!name}"
        exit 1
      fi
      printf -v "$name" '%s' "$(cd "${!name}" && pwd)"
      export "$name"
    fi
  done
}

validate_android_onnxruntime() {
  local library_name=libonnxruntime.a

  if [ -z "${SHERPA_ONNXRUNTIME_LIB_DIR:-}" ] || \
    [ -z "${SHERPA_ONNXRUNTIME_INCLUDE_DIR:-}" ]; then
    echo "Error: ONNX Runtime library and include directories must be set"
    exit 1
  fi
  if [ ! -d "$SHERPA_ONNXRUNTIME_LIB_DIR" ]; then
    echo "Error: ONNX Runtime library directory does not exist: $SHERPA_ONNXRUNTIME_LIB_DIR"
    exit 1
  fi
  if [ ! -d "$SHERPA_ONNXRUNTIME_INCLUDE_DIR" ]; then
    echo "Error: ONNX Runtime include directory does not exist: $SHERPA_ONNXRUNTIME_INCLUDE_DIR"
    exit 1
  fi

  if [ "$BUILD_SHARED_LIBS" == ON ]; then
    library_name=libonnxruntime.so
  fi
  if [ ! -f "$SHERPA_ONNXRUNTIME_LIB_DIR/$library_name" ]; then
    echo "Error: $library_name does not exist in $SHERPA_ONNXRUNTIME_LIB_DIR"
    exit 1
  fi
}

resolve_android_onnxruntime_from_root() {
  local abi="$1"

  # The runtime root is the extracted shared Android package. Static archives
  # are ABI-specific packages and are resolved by download_android_onnxruntime_static.
  if [ "$BUILD_SHARED_LIBS" != ON ]; then
    return
  fi
  if [ -z "${SHERPA_ONNXRUNTIME_LIB_DIR:-}" ]; then
    SHERPA_ONNXRUNTIME_LIB_DIR="$SHERPA_ONNX_ONNXRUNTIME_ROOT/jni/$abi"
    export SHERPA_ONNXRUNTIME_LIB_DIR
  fi
  if [ -z "${SHERPA_ONNXRUNTIME_INCLUDE_DIR:-}" ]; then
    SHERPA_ONNXRUNTIME_INCLUDE_DIR="$SHERPA_ONNX_ONNXRUNTIME_ROOT/headers"
    export SHERPA_ONNXRUNTIME_INCLUDE_DIR
  fi
}

download_android_onnxruntime_shared() {
  local build_dir="$1"
  local abi="$2"
  local version="${SHERPA_ONNX_ONNXRUNTIME_VERSION:-1.32.0}"
  local runtime_dir="$build_dir/$version"
  local archive="onnxruntime-android-${version}.zip"

  if [ ! -f "$runtime_dir/jni/$abi/libonnxruntime.so" ] || \
    [ ! -d "$runtime_dir/headers" ]; then
    mkdir -p "$runtime_dir"
    pushd "$runtime_dir"
    wget -c -q "https://github.com/csukuangfj/onnxruntime-libs/releases/download/v${version}/$archive"
    unzip -o "$archive"
    rm "$archive"
    if [ -d "onnxruntime-android-${version}" ]; then
      mv "onnxruntime-android-${version}"/* .
      rm -rf "onnxruntime-android-${version}"
    fi
    popd
  fi

  if [ -z "${SHERPA_ONNXRUNTIME_LIB_DIR:-}" ]; then
    SHERPA_ONNXRUNTIME_LIB_DIR="$runtime_dir/jni/$abi"
    export SHERPA_ONNXRUNTIME_LIB_DIR
  fi
  if [ -z "${SHERPA_ONNXRUNTIME_INCLUDE_DIR:-}" ]; then
    SHERPA_ONNXRUNTIME_INCLUDE_DIR="$runtime_dir/headers"
    export SHERPA_ONNXRUNTIME_INCLUDE_DIR
  fi
}

download_android_onnxruntime_static() {
  local build_dir="$1"
  local abi="$2"
  local version="${SHERPA_ONNX_ONNXRUNTIME_VERSION:-1.32.0}"
  local runtime_dir="$build_dir/${version}-static"
  local package="onnxruntime-android-${abi}-static_lib-${version}"
  local archive="${package}.zip"

  if [ ! -f "$runtime_dir/lib/libonnxruntime.a" ] || \
    [ ! -d "$runtime_dir/include" ]; then
    rm -rf "$runtime_dir"
    wget -c -q "https://github.com/csukuangfj/onnxruntime-libs/releases/download/v${version}/$archive"
    unzip -o "$archive"
    rm "$archive"
    mv "$package" "$runtime_dir"
  fi

  if [ -z "${SHERPA_ONNXRUNTIME_LIB_DIR:-}" ]; then
    SHERPA_ONNXRUNTIME_LIB_DIR="$runtime_dir/lib"
    export SHERPA_ONNXRUNTIME_LIB_DIR
  fi
  if [ -z "${SHERPA_ONNXRUNTIME_INCLUDE_DIR:-}" ]; then
    SHERPA_ONNXRUNTIME_INCLUDE_DIR="$runtime_dir/include"
    export SHERPA_ONNXRUNTIME_INCLUDE_DIR
  fi
}

resolve_android_onnxruntime() {
  local build_dir="$1"
  local abi="$2"

  if [ -n "${SHERPA_ONNX_ONNXRUNTIME_ROOT:-}" ]; then
    resolve_android_onnxruntime_from_root "$abi"
  fi
  if [ -z "${SHERPA_ONNXRUNTIME_LIB_DIR:-}" ] || \
    [ -z "${SHERPA_ONNXRUNTIME_INCLUDE_DIR:-}" ]; then
    if [ "$BUILD_SHARED_LIBS" == ON ]; then
      download_android_onnxruntime_shared "$build_dir" "$abi"
    else
      download_android_onnxruntime_static "$build_dir" "$abi"
    fi
  fi

  validate_android_onnxruntime
  echo "SHERPA_ONNXRUNTIME_LIB_DIR: $SHERPA_ONNXRUNTIME_LIB_DIR"
  echo "SHERPA_ONNXRUNTIME_INCLUDE_DIR: $SHERPA_ONNXRUNTIME_INCLUDE_DIR"
}
