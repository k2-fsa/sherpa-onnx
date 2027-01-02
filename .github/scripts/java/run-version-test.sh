#!/usr/bin/env bash
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

set -e

"$repo_root/.github/scripts/java/run-example.sh" VersionTest

