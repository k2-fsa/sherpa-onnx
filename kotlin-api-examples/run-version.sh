#!/usr/bin/env bash

set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source ./test-common.sh

out_filename=test_version.jar
kotlinc-jvm -include-runtime -d $out_filename \
  test_version.kt \
  VersionInfo.kt

ls -lh $out_filename

java -Djava.library.path=../build/lib -jar $out_filename
