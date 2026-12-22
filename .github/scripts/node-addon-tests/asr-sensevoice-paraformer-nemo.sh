#!/usr/bin/env bash
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../common.sh"
d=nodejs-addon-examples
echo "dir: $d"
cd "$SCRIPT_DIR/../../../$d"
arch=$(node -p "require('os').arch()")
platform=$(node -p "require('os').platform()")
node_version=$(node -p "process.versions.node.split('.')[0]")

echo "----------asr----------"

if [[ $arch != "ia32" && $platform != "win32" ]]; then
  download_and_extract https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-fast-conformer-ctc-be-de-en-es-fr-hr-it-pl-ru-uk-20k.tar.bz2

  node ./test_asr_non_streaming_nemo_ctc.js
  rm -rf sherpa-onnx-nemo-fast-conformer-ctc-be-de-en-es-fr-hr-it-pl-ru-uk-20k

  download_and_extract https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2

  node ./test_asr_non_streaming_sense_voice.js

  download_and_extract https://github.com/k2-fsa/sherpa-onnx/releases/download/hr-files/dict.tar.bz2

  download https://github.com/k2-fsa/sherpa-onnx/releases/download/hr-files/replace.fst
  download https://github.com/k2-fsa/sherpa-onnx/releases/download/hr-files/test-hr.wav
  download https://github.com/k2-fsa/sherpa-onnx/releases/download/hr-files/lexicon.txt

  node ./test_asr_non_streaming_sense_voice_with_hr.js

  download https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx

  # The example uses a microphone and is documented for local use; CI runs
  # the same VAD stream bindings in test_vad_models.js without hardware input.

  rm -rf sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17
  rm -rf dict replace.fst test-hr.wav lexicon.txt silero_vad.onnx

  download_and_extract https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-paraformer-zh-2023-09-14.tar.bz2

  node ./test_asr_non_streaming_paraformer.js

  rm -f itn*

  download https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/itn_zh_number.fst
  download https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/itn-zh-number.wav

  node ./test_asr_non_streaming_paraformer_itn.js

  rm -rf sherpa-onnx-paraformer-zh-2023-09-14
fi
