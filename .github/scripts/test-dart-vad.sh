#!/usr/bin/env bash

set -ex
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for group in vad-basic vad-ctc vad-transducer vad-sensevoice; do
  bash "$SCRIPT_DIR/dart/test-group.sh" "$group"
done
