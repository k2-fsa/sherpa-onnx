#!/usr/bin/env bash

set -ex
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"
log() {
  # This function is from espnet
  local fname=${BASH_SOURCE[1]##*/}
  echo -e "$(date '+%Y-%m-%d %H:%M:%S') (${fname}:${BASH_LINENO[0]}:${FUNCNAME[1]}) $*"
}

if [ -z $EXE ]; then
  EXE=./build/bin/sherpa-onnx-offline-source-separation
fi

echo "EXE is $EXE"
echo "PATH: $PATH"

which $EXE

log "------------------------------------------------------------"
log "Run spleeter"
log "------------------------------------------------------------"
download_and_extract https://github.com/k2-fsa/sherpa-onnx/releases/download/source-separation-models/sherpa-onnx-spleeter-2stems-fp16.tar.bz2

download https://github.com/k2-fsa/sherpa-onnx/releases/download/source-separation-models/qi-feng-le-zh.wav

$EXE \
  --spleeter-vocals=sherpa-onnx-spleeter-2stems-fp16/vocals.fp16.onnx \
  --spleeter-accompaniment=sherpa-onnx-spleeter-2stems-fp16/accompaniment.fp16.onnx \
  --num-threads=2 \
  --debug=1 \
  --input-wav=./qi-feng-le-zh.wav \
  --output-vocals-wav=spleeter_output_vocals.wav \
  --output-accompaniment-wav=spleeter_output_accompaniment.wav

log "------------------------------------------------------------"
log "Run UVR"
log "------------------------------------------------------------"
download https://github.com/k2-fsa/sherpa-onnx/releases/download/source-separation-models/UVR-MDX-NET-Voc_FT.onnx

$EXE \
  --debug=1 \
  --num-threads=2 \
  --uvr-model=./UVR-MDX-NET-Voc_FT.onnx \
  --input-wav=./qi-feng-le-zh.wav \
  --output-vocals-wav=uvr_output_vocals.wav \
  --output-accompaniment-wav=uvr_output_non_vocals.wav

# Available only if it is built with SHERPA_ONNX_ENABLE_TESTS=ON
if command -v offline-source-separation-test; then
  log "stop from the progress callback"
  cp -r sherpa-onnx-spleeter-2stems-fp16 /tmp/
  cp UVR-MDX-NET-Voc_FT.onnx /tmp/
  cp qi-feng-le-zh.wav /tmp/
  offline-source-separation-test
fi

rm -rf sherpa-onnx-spleeter-2stems-fp16
rm ./UVR-MDX-NET-Voc_FT.onnx \

mkdir source-separation-wavs
mv qi-feng-le-zh.wav source-separation-wavs
mv spleeter_*.wav ./source-separation-wavs
mv uvr_*.wav ./source-separation-wavs
