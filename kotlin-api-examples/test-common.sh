#!/usr/bin/env bash
# Shared environment for the standalone Kotlin examples. Build JNI libraries
# into ../build/lib first, or download them using kotlin-platform.yaml.

export LD_LIBRARY_PATH="$PWD/../build/lib:${LD_LIBRARY_PATH:-}"
export DYLD_LIBRARY_PATH="$PWD/../build/lib:${DYLD_LIBRARY_PATH:-}"
export PATH="$PWD/../build/lib:$PATH"

# Windows checkouts can contain symlink targets as plain text files.
for source_file in ../sherpa-onnx/kotlin-api/*.kt; do
  target="$(basename "$source_file")"
  if [[ -f "$target" && ! -L "$target" ]]; then
    cp "$source_file" "$target"
  fi
done

function setupPhonemize() {
  # Download the piper-phonemize JVM jar and the native jar for this platform.
  # The espeak-ng-data used by the phonemizer is embedded in those jars; it
  # only feeds piper-phonemize, not sherpa-onnx.
  PIPER_PHONEMIZE_VERSION=v1.6.2
  PIPER_BASE_URL=https://jitpack.io/com/github/csukuangfj/piper-phonemize

  # The native jar must match the JVM's architecture, not the shell's: Git
  # Bash on Windows ARM reports x86_64 while the JVM is aarch64. This mirrors
  # LibraryUtils.getOsArch() so the jar's internal resource path is found.
  jvm_props=$(java -XshowSettings:properties -version 2>&1)
  jvm_os=$(printf '%s\n' "$jvm_props" | sed -n 's/.*os\.name = //p' | head -1 |
    tr '[:upper:]' '[:lower:]')
  jvm_arch=$(printf '%s\n' "$jvm_props" | sed -n 's/.*os\.arch = //p' | head -1 |
    tr '[:upper:]' '[:lower:]')

  case "$jvm_os" in
    *mac* | *darwin*) piper_os=osx ;;
    *win*) piper_os=win ;;
    *nux*) piper_os=linux ;;
    *)
      echo "Unsupported OS: $jvm_os" >&2
      exit 1
      ;;
  esac

  case "$jvm_arch" in
    amd64* | x86_64*) piper_arch=x64 ;;
    aarch64* | arm64*)
      if [ "$piper_os" = "win" ]; then piper_arch=arm64; else piper_arch=aarch64; fi
      ;;
    x86*) piper_arch=x86 ;;
    arm*) piper_arch=arm ;;
    *)
      echo "Unsupported architecture: $jvm_arch" >&2
      exit 1
      ;;
  esac

  piper_plat="$piper_os-$piper_arch"

  PIPER_JVM_JAR=piper-phonemize-jvm-$PIPER_PHONEMIZE_VERSION.jar
  piper_native_jar=piper-phonemize-native-lib-$piper_plat-$PIPER_PHONEMIZE_VERSION.jar

  if [ ! -f ./$PIPER_JVM_JAR ]; then
    curl -fSL -O $PIPER_BASE_URL/piper-phonemize-jvm/$PIPER_PHONEMIZE_VERSION/$PIPER_JVM_JAR
  fi

  if [ ! -f ./$piper_native_jar ]; then
    curl -fSL -O \
      $PIPER_BASE_URL/piper-phonemize-native-lib-$piper_plat/$PIPER_PHONEMIZE_VERSION/$piper_native_jar
  fi

  case "$jvm_os" in
    *win*) piper_sep=';' ;;
    *) piper_sep=':' ;;
  esac

  export PIPER_CLASSPATH="$PIPER_JVM_JAR$piper_sep$piper_native_jar"
}

function downloadVadModels() {
  if [ ! -f ./silero_vad.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
  fi

  if [ ! -f ./ten-vad.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx
  fi

  if [ ! -f ./fire_red_vad.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx
  fi

  for wav in Obama.wav lei-jun-test.wav; do
    if [ ! -f ./$wav ]; then
      curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$wav
    fi
  done
}
