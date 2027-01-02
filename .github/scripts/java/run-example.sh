#!/usr/bin/env bash

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
examples="$repo_root/java-api-examples"

if [[ -z "${JAVA_BUILD_TOOL:-}" || -z "${JAVA_PROJECT_DIR:-}" ]]; then
  echo "JAVA_BUILD_TOOL and JAVA_PROJECT_DIR must be set by Java CI." >&2
  exit 1
fi
if [[ -z "${JAVA_MAVEN_REPO:-}" || ! -d "$JAVA_MAVEN_REPO" ]]; then
  echo "JAVA_MAVEN_REPO must point to the Maven repository built by Java CI." >&2
  exit 1
fi
if [[ -z "${JAVA_NATIVE_CLASSIFIER:-}" ]]; then
  echo "JAVA_NATIVE_CLASSIFIER must be set by Java CI." >&2
  exit 1
fi
if [[ $# -lt 1 ]]; then
  echo "Usage: run-example.sh MainClass [args...]" >&2
  exit 2
fi

main_class="$1"
shift
example_args="$*"
cd "$JAVA_PROJECT_DIR"

case "$JAVA_BUILD_TOOL" in
  maven)
    maven_working_directory="$examples"
    if command -v cygpath >/dev/null 2>&1; then
      maven_working_directory="$(cygpath -m "$maven_working_directory")"
    fi
    command=(mvn --batch-mode "-Dmaven.repo.local=$JAVA_MAVEN_REPO"
      "-Dsherpa.native.classifier=$JAVA_NATIVE_CLASSIFIER"
      -Dexec.executable=java
      "-Dexec.workingdir=$maven_working_directory"
      compile)
    example_args_string="-cp %classpath $main_class"
    if [[ -n "$example_args" ]]; then
      example_args_string="$example_args_string $example_args"
    fi
    command+=("-Dexec.args=$example_args_string" exec:exec)
    "${command[@]}"
    ;;
  gradle)
    gradle_maven_repo="$JAVA_MAVEN_REPO"
    if command -v cygpath >/dev/null 2>&1; then
      gradle_maven_repo="$(cygpath -m "$gradle_maven_repo")"
    fi
    command=(./gradlew --no-daemon "-PmavenRepoPath=$gradle_maven_repo"
      "-PnativeClassifier=$JAVA_NATIVE_CLASSIFIER"
      "-PexampleMainClass=$main_class" run)
    if [[ -n "$example_args" ]]; then
      command+=("--args=\"$example_args\"")
    fi
    "${command[@]}"
    ;;
  gradle-kts)
    gradle_maven_repo="$JAVA_MAVEN_REPO"
    if command -v cygpath >/dev/null 2>&1; then
      gradle_maven_repo="$(cygpath -m "$gradle_maven_repo")"
    fi
    command=(./gradlew --no-daemon "-PmavenRepoPath=$gradle_maven_repo"
      "-PnativeClassifier=$JAVA_NATIVE_CLASSIFIER"
      "-PexampleMainClass=$main_class" run)
    if [[ -n "$example_args" ]]; then
      command+=("--args=\"$example_args\"")
    fi
    "${command[@]}"
    ;;
  *)
    echo "Unsupported Java build tool: $JAVA_BUILD_TOOL" >&2
    exit 2
    ;;
esac
