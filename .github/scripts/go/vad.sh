#!/usr/bin/env bash
set -euxo pipefail

case "${VAD_MODEL:-silero}" in
  silero) vad_file=silero_vad.onnx ;;
  ten) vad_file=ten-vad.onnx ;;
  fire-red) vad_file=fire_red_vad.onnx ;;
  *) echo "Unknown VAD model: $VAD_MODEL" >&2; exit 1 ;;
esac

cd go-api-examples
if [ ! -f lei-jun-test.wav ]; then
  curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/lei-jun-test.wav
fi

for example in vad vad-asr-sense-voice; do
  (
    cd "$example"
    rm -f silero_vad.onnx ten-vad.onnx fire_red_vad.onnx seg-*.wav
    curl -fSL -O "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$vad_file"
    bash ./run.sh ../lei-jun-test.wav | tee vad-output.txt
    if [ "$example" = vad-asr-sense-voice ]; then
      grep -Eq '^[0-9]+\.[0-9]+ -- [0-9]+\.[0-9]+: .+' vad-output.txt
    else
      ls -lh seg-*.wav
    fi
  )
done
