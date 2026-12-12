#!/usr/bin/env bash

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

for shard in version-vosk forced-alignment speech-enhancement tts asr speech-enhancement-asr speaker-diarization sense-voice-offline vad-moonshine-silero vad-moonshine-ten vad-moonshine-fire-red vad-whisper-silero vad-whisper-ten vad-whisper-fire-red vad-sense-voice-silero vad-sense-voice-ten vad-sense-voice-fire-red; do
  echo "===== Node.js WASM test shard: ${shard} ====="
  "$SCRIPT_DIR/test-nodejs-npm-${shard}.sh"
done
